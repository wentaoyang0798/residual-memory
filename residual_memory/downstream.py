"""Greedy downstream scores and answer-only post-training batches."""

import collections
import contextlib
import difflib
import json
import math
import random
import re
import string
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from . import caches
from . import kv_baselines as kv
from .memory import memory_disabled
from .segments import SegmentRunner, autocast

CONDITIONS = ("window", "memory", "full", "bm25", "sliding", "snapkv")
WINDOW = 512


class Suite:
    """tokens.npy (all prompts and first gold answers, concatenated), examples.jsonl (offsets and metadata) and
    manifest.json."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.tokens = np.load(self.root / "tokens.npy", mmap_mode="r")
        self.examples = [
            json.loads(line) for line in (self.root / "examples.jsonl").read_text(encoding="utf-8").splitlines()
        ]

    def prompt(self, example):
        return np.asarray(
            self.tokens[example["prompt_start"] : example["prompt_start"] + example["prompt_tokens"]],
            dtype=np.int64,
        )

    def answer(self, example):
        return np.asarray(
            self.tokens[example["answer_start"] : example["answer_start"] + example["answer_tokens"]],
            dtype=np.int64,
        )


def first_line(text):
    return text.lstrip("\n").split("\n")[0]


def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_f1(prediction, truth):
    p, t = normalize(prediction).split(), normalize(truth).split()
    common = sum((collections.Counter(p) & collections.Counter(t)).values())
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)


def code_similarity(prediction, truth):
    """LongBench's code_sim_score: the first line without a backtick or comment marker, scored with fuzz.ratio
    (difflib's ratio, as fuzzywuzzy computes it without python-Levenshtein)."""
    line = ""
    for candidate in prediction.lstrip("\n").split("\n"):
        if "`" not in candidate and "#" not in candidate and "//" not in candidate:
            line = candidate
            break
    return round(100 * difflib.SequenceMatcher(None, line, truth).ratio()) / 100


BABILONG_LABELS = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]


def babilong_correct(target, output, question):
    """BABILong's compare_answers for qa1-qa3: the target is the only location label in the output's first sentence that
    the question does not name."""
    output = output.lower().split(".")[0].split("<context>")[0].split("<example>")[0].split("Question")[0]
    in_question = {label for label in BABILONG_LABELS if label in question.lower()}
    in_output = {label for label in BABILONG_LABELS if label in output} - in_question
    return target.lower() in in_output and len(in_output) == 1


def score(example, output, question=""):
    answers, metric = example["answers"], example["metric"]
    if metric == "contains_all":  # RULER string_match_all
        return float(all(a.lower() in output.lower() for a in answers))
    if metric == "contains_share":  # RULER string_match_all as a share
        return sum(a.lower() in output.lower() for a in answers) / len(answers)
    if metric == "babilong":
        return float(babilong_correct(answers[0], output, question))
    if metric == "qa_f1":
        return max(qa_f1(output, a) for a in answers)
    if metric == "code_sim":
        return max(code_similarity(output, a) for a in answers)
    if metric == "code_line":
        line = first_line(output)
        return dict(
            exact=float(line.strip() == answers[0].strip()), similarity=code_similarity(line, answers[0].strip())
        )
    raise ValueError("Unknown metric " + metric)


def split(prompt, generate):
    """(history, visible window): the window is the prompt's last 512 - G tokens."""
    keep = min(len(prompt), WINDOW - generate)
    return prompt[: len(prompt) - keep], prompt[len(prompt) - keep :]


def bm25_select(history, query, budget=356, chunk=64, k1=1.2, b=0.75):
    """BM25 over ``chunk``-token pieces of the history with token ids as terms; the best pieces up to ``budget`` tokens,
    returned in prompt order."""
    if len(history) == 0:
        return history
    pieces = [history[i : i + chunk] for i in range(0, len(history), chunk)]
    counts = [collections.Counter(p.tolist()) for p in pieces]
    frequency = collections.Counter(t for c in counts for t in c)
    average = sum(len(p) for p in pieces) / len(pieces)
    terms = set(query.tolist())
    scores = []
    for piece, c in zip(pieces, counts):
        total = 0.0
        for term in terms:
            if term in c:
                idf = math.log(1 + (len(pieces) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                total += idf * c[term] * (k1 + 1) / (c[term] + k1 * (1 - b + b * len(piece) / average))
        scores.append(total)
    chosen, used = [], 0
    for index in sorted(range(len(pieces)), key=lambda i: (-scores[i], -i)):
        if used + len(pieces[index]) > budget:
            continue
        chosen.append(index)
        used += len(pieces[index])
    return np.concatenate([pieces[i] for i in sorted(chosen)]) if chosen else history[:0]


def stop_tokens(tokenizer, vocabulary):
    """Token ids that end an answer: end-of-text ids, and ids whose text holds a newline."""
    end = set(tokenizer.convert_tokens_to_ids(["<|endoftext|>", "<|im_end|>"]))
    newline = {i for i in range(vocabulary) if "\n" in tokenizer.decode([i], skip_special_tokens=False)}
    return dict(end=end, newline=newline)


def _device(model):
    return model.get_input_embeddings().weight.device


def _greedy(model, cache, first_logits, generate, stops, device, start_position):
    """Greedy decoding from ``first_logits`` with a KV cache; returns the new token ids."""
    out, logits, position = [], first_logits, start_position
    for step in range(generate):
        token = int(logits.argmax())
        if token in stops["end"] or (step > 0 and token in stops["newline"]):
            break
        out.append(token)
        result = model.model(
            input_ids=torch.tensor([[token]], device=device),
            position_ids=torch.tensor([[position]], device=device),
            past_key_values=cache,
            use_cache=True,
        )
        position += 1
        logits = model.lm_head(result.last_hidden_state[0, -1]).float()
    return out


def _answer_nll(model, cache, context_logits, answer, device, start_position):
    """Teacher-forced mean NLL of the gold answer after the context (extends the cache by the answer)."""
    if len(answer) == 0:
        return None
    losses = [float(F.cross_entropy(context_logits[None], torch.tensor([int(answer[0])], device=device)))]
    if len(answer) > 1:
        ids = torch.tensor(answer[:-1][None], device=device)
        result = model.model(
            input_ids=ids,
            position_ids=torch.arange(start_position, start_position + len(answer) - 1, device=device)[None],
            past_key_values=cache,
            use_cache=True,
        )
        logits = model.lm_head(result.last_hidden_state[0]).float()
        losses += F.cross_entropy(logits, torch.tensor(answer[1:], device=device), reduction="none").tolist()
    return float(np.mean(losses))


def _prefill(model, ids, device, cache=None, start=0):
    """One forward over ``ids`` into ``cache``. From an empty cache no mask is needed, so SDPA keeps its fused kernels
    (memory linear in length, which a 128k prompt needs); a short input over an existing cache takes the masked path."""
    fresh = cache is None
    cache = DynamicCache() if fresh else cache
    kernels = contextlib.nullcontext()
    if fresh and device.type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        kernels = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    part = torch.tensor(np.asarray(ids)[None], device=device)
    with kernels:
        result = model.model(
            input_ids=part,
            position_ids=torch.arange(start, start + part.shape[1], device=device)[None],
            past_key_values=cache,
            use_cache=True,
        )
    return cache, result.last_hidden_state


@torch.no_grad()
def frozen_conditions(model, prompt, answer, generate, stops, conditions):
    """The frozen-model conditions for one example: {condition: (new ids, answer NLL, seconds)}."""
    device = _device(model)
    history, window = split(prompt, generate)
    out = {}

    def run(context, positions_start=0, cache=None, name=None):
        began = time.perf_counter()
        cache, hidden = _prefill(model, context, device, cache=cache, start=positions_start)
        logits = model.lm_head(hidden[0, -1]).float()
        nll = _answer_nll(model, cache, logits, answer, device, positions_start + len(context))
        if len(answer) > 1:
            cache.crop(-(len(answer) - 1))  # back to the prompt before decoding
        generated = _greedy(model, cache, logits, generate, stops, device, positions_start + len(context))
        out[name] = (generated, nll, time.perf_counter() - began)

    if "window" in conditions:
        run(window, name="window")
    if "bm25" in conditions:
        run(np.concatenate([bm25_select(history, window), window]), name="bm25")
    if "sliding" in conditions:
        budget = caches.kv_tokens(caches.BUDGET, 2)
        cache = None
        if len(history):
            cache, _ = _prefill(model, history[-budget:], device)
            cache = caches.as_cache(caches.rounded_layers(caches.layers_of(cache), 2))
        run(window, positions_start=min(len(history), budget), cache=cache, name="sliding")
    if ("full" in conditions or "snapkv" in conditions) and len(history):
        # One forward over the whole prompt serves both: its last position is the full-context condition, and the same
        # pass records SnapKV's scores (the prompt's last 32 tokens attending over the history).
        began = time.perf_counter()
        cut = len(history)
        observe = min(kv.OBSERVE, len(window))
        kv.RECORDER.scores, kv.RECORDER.mass = {}, {}
        with kv.recording(model):
            kv.RECORDER.plan = dict(
                cuts=[cut],
                mass_rows=None,
                observe=[
                    torch.arange(len(prompt) - observe, len(prompt), device=device)
                    if "snapkv" in conditions
                    else None
                ],
            )
            try:
                cache, hidden = _prefill(model, prompt, device)
            finally:
                kv.RECORDER.plan = None
        scores = {layer: values[0] for layer, values in kv.RECORDER.scores.items() if 0 in values}
        kv.RECORDER.scores, kv.RECORDER.mass = {}, {}
        logits = model.lm_head(hidden[0, -1]).float()
        del hidden
        shared = time.perf_counter() - began
        pruned = None
        if "snapkv" in conditions:
            layers = [(entry.keys, entry.values) for entry in cache.layers]
            pruned = kv._pruned_cache(
                layers, kv._select(0, cut, caches.kv_tokens(caches.BUDGET, 16, True), scores, "snapkv", device)
            )
            del layers
        if "full" in conditions:
            began = time.perf_counter()
            nll = _answer_nll(model, cache, logits, answer, device, len(prompt))
            if len(answer) > 1:
                cache.crop(-(len(answer) - 1))
            generated = _greedy(model, cache, logits, generate, stops, device, len(prompt))
            out["full"] = (generated, nll, time.perf_counter() - began + shared)
        del cache
        if pruned is not None:
            run(window, positions_start=cut, cache=pruned, name="snapkv")  # the window keeps its true positions
            out["snapkv"] = out["snapkv"][:2] + (out["snapkv"][2] + shared,)
    elif "full" in conditions or "snapkv" in conditions:
        for name in ("full", "snapkv"):
            if name in conditions:
                run(window, name=name)
    return out


@torch.no_grad()
def memory_condition(runner, prompts, answers, generate, stops):
    """The trained memory, one example per lane. Each lane's earlier prompt is written in 256-token segments, right-
    aligned so every lane's last written segment (its raw prefix) ends where its window starts. Answers are then read
    off the window segment greedily, the state restored before each step so nothing generated is written. Returns per
    lane (new ids, answer NLL), and the seconds spent writing."""
    model, device, lanes, window_size = runner.model, runner.device, runner.batch, runner.window
    if len(prompts) > lanes:
        raise ValueError("More examples than lanes")
    windows = [p[len(p) - min(len(p), WINDOW // 2 - generate) :] for p in prompts]
    written = [p[: len(p) - len(w)] for p, w in zip(prompts, windows)]
    count = max(math.ceil(len(w) / window_size) for w in written) if any(len(w) for w in written) else 0
    runner.reset()
    began = time.perf_counter()
    for index in range(count):
        x = torch.zeros((lanes, window_size), dtype=torch.long, device=device)
        mask = torch.zeros_like(x, dtype=torch.bool)
        for lane, ids in enumerate(written):
            end = len(ids) - (count - 1 - index) * window_size
            if end <= 0:
                continue
            part = ids[max(0, end - window_size) : end]
            x[lane, window_size - len(part) :] = torch.as_tensor(part, device=device)
            mask[lane, window_size - len(part) :] = True
        runner.segment(x, mask)
    write_seconds = time.perf_counter() - began
    saved = runner.snapshot()
    generated, done = [[] for _ in prompts], [False] * len(prompts)
    for step in range(generate):
        x = torch.zeros((lanes, window_size), dtype=torch.long, device=device)
        mask = torch.zeros_like(x, dtype=torch.bool)
        last = []
        for lane, (window, new) in enumerate(zip(windows, generated)):
            ids = np.concatenate([window, np.asarray(new, dtype=np.int64)])
            x[lane, : len(ids)] = torch.as_tensor(ids, device=device)
            mask[lane, : len(ids)] = True
            last.append(len(ids) - 1)
        runner.restore(saved)
        hidden = runner.segment(x, mask, return_hidden=True)["hidden"][
            torch.arange(len(prompts)), torch.tensor(last)
        ]
        logits = model.lm_head(hidden.to(model.lm_head.weight.dtype)).float()
        for lane in range(len(prompts)):
            if done[lane]:
                continue
            token = int(logits[lane].argmax())
            if token in stops["end"] or (step > 0 and token in stops["newline"]):
                done[lane] = True
                continue
            generated[lane].append(token)
        if all(done):
            break
    # teacher-forced answer NLL: the window, then the gold answer, in one segment per lane
    x = torch.zeros((lanes, window_size), dtype=torch.long, device=device)
    mask = torch.zeros_like(x, dtype=torch.bool)
    y = torch.full_like(x, -100)
    for lane, (window, answer) in enumerate(zip(windows, answers)):
        answer = answer[: max(0, window_size - len(window))]
        ids = np.concatenate([window, answer])
        x[lane, : len(ids)] = torch.as_tensor(ids, device=device)
        mask[lane, : len(ids)] = True
        if len(answer):
            y[lane, len(window) - 1 : len(ids) - 1] = torch.as_tensor(answer, device=device)
    runner.restore(saved)
    nll = runner.segment(x, mask, targets=y)["nll"]
    nll = [
        float(nll[lane][y[lane] != -100].mean()) if bool((y[lane] != -100).any()) else None
        for lane in range(len(prompts))
    ]
    runner.reset()
    return [(generated[i], nll[i]) for i in range(len(prompts))], write_seconds


@torch.no_grad()
def run_downstream(model, suite, tokenizer, *, conditions=CONDITIONS, lanes=16, progress=None, limit=None):
    """Every example under every condition. Returns the per-example records and summaries."""
    decode = lambda ids: tokenizer.decode(list(ids), skip_special_tokens=False)
    stops = stop_tokens(tokenizer, model.config.vocab_size)
    examples = suite.examples[:limit] if limit else suite.examples
    records = {
        e["example_id"]: dict(
            example_id=e["example_id"],
            task=e["task"],
            family=e["family"],
            length=e["length"],
            prompt_tokens=e["prompt_tokens"],
            metric=e["metric"],
            conditions={},
        )
        for e in examples
    }
    frozen = [c for c in conditions if c != "memory"]
    started = time.perf_counter()
    device = _device(model)
    if frozen:
        disabled = memory_disabled(model) if hasattr(model, "residual_memory") else contextlib.nullcontext()
        with disabled, autocast(device):
            for number, example in enumerate(examples):
                if progress:
                    progress(f"frozen {number + 1}/{len(examples)} {example['example_id']}")
                prompt, answer = suite.prompt(example), suite.answer(example)
                for name, (ids, nll, seconds) in frozen_conditions(
                    model, prompt, answer, example["max_new_tokens"], stops, frozen
                ).items():
                    text = decode(ids)
                    records[example["example_id"]]["conditions"][name] = dict(
                        output=text,
                        score=score(example, text, example.get("question", "")),
                        answer_nll=nll,
                        seconds=seconds,
                    )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    if "memory" in conditions:
        runner = SegmentRunner(model, lanes)
        by_budget = collections.defaultdict(
            list
        )  # lanes of similar length and the same answer budget run together
        for example in sorted(examples, key=lambda e: e["prompt_tokens"]):
            by_budget[example["max_new_tokens"]].append(example)
        groups = [rows[i : i + lanes] for _, rows in sorted(by_budget.items()) for i in range(0, len(rows), lanes)]
        for number, group in enumerate(groups):
            if progress:
                progress(f"memory {number + 1}/{len(groups)}")
            prompts = [suite.prompt(e) for e in group]
            results, seconds = memory_condition(
                runner, prompts, [suite.answer(e) for e in group], group[0]["max_new_tokens"], stops
            )
            for example, (ids, nll) in zip(group, results):
                text = decode(ids)
                records[example["example_id"]]["conditions"]["memory"] = dict(
                    output=text,
                    score=score(example, text, example.get("question", "")),
                    answer_nll=nll,
                    seconds=seconds / len(group),
                )
        runner.memory.state = None
    rows = list(records.values())
    return dict(
        conditions=list(conditions), records=rows, summary=summarize(rows), seconds=time.perf_counter() - started
    )


def summarize(rows):
    """Mean score (and mean answer NLL) per task@length and condition; mean score per family and condition."""
    table, families = {}, {}
    for row in rows:
        for name, value in row["conditions"].items():
            s = value["score"]["similarity"] if isinstance(value["score"], dict) else value["score"]
            cell = table.setdefault(f"{row['task']}@{row['length']}", {}).setdefault(
                name, dict(score=0.0, nll=0.0, n=0, n_nll=0)
            )
            family = families.setdefault(row["family"], {}).setdefault(name, dict(score=0.0, n=0))
            cell["score"] += s
            cell["n"] += 1
            family["score"] += s
            family["n"] += 1
            if value["answer_nll"] is not None:
                cell["nll"] += value["answer_nll"]
                cell["n_nll"] += 1
    for cells in table.values():
        for cell in cells.values():
            cell["score"] /= cell["n"]
            cell["nll"] = cell["nll"] / cell["n_nll"] if cell["n_nll"] else None
    for cells in families.values():
        for cell in cells.values():
            cell["score"] /= cell["n"]
    return dict(by_task=table, by_family=families)


def qa_packets(suite, lanes, segments, window=256, seed=123905):
    """Training packets from a QA suite: one example per lane, right-aligned so its answer ends the packet, every lane's
    memory emptied at the packet's start, and the loss on the gold answer tokens alone. A packet spans as many segments
    as its longest example needs (at most ``segments``); longer examples are skipped. Yields (packet, example ids)."""
    limit = segments * window
    order = [
        e for e in suite.examples if e["prompt_tokens"] + e["answer_tokens"] <= limit and e["answer_tokens"] > 0
    ]
    random.Random(seed).shuffle(order)
    for start in range(0, len(order) - lanes + 1, lanes):
        group = order[start : start + lanes]
        count = math.ceil(max(e["prompt_tokens"] + e["answer_tokens"] for e in group) / window)
        span = count * window
        inputs = torch.zeros((lanes, span), dtype=torch.long)
        targets = torch.full((lanes, span), -100, dtype=torch.long)
        mask = torch.zeros((lanes, span), dtype=torch.bool)
        for lane, example in enumerate(group):
            ids = np.concatenate([suite.prompt(example), suite.answer(example)])
            begin = span - len(ids)
            inputs[lane, begin:] = torch.as_tensor(ids)
            mask[lane, begin:] = True
            first = begin + example["prompt_tokens"] - 1  # the position that predicts the first answer token
            targets[lane, first : span - 1] = torch.as_tensor(ids[example["prompt_tokens"] :])
        shape = lambda x, count=count: x.view(lanes, count, window).transpose(0, 1).contiguous()
        resets = torch.zeros((count, lanes), dtype=torch.bool)
        resets[0] = True
        packet = dict(
            inputs=shape(inputs),
            targets=shape(targets),
            mask=shape(mask),
            resets=resets,
            resets_after=torch.zeros_like(resets),
            num_targets=int((targets != -100).sum()),
        )
        yield packet, [e["example_id"] for e in group]
