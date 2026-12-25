"""Build the pinned QA training set and downstream evaluation suite."""

import argparse
import ast
import csv
import hashlib
import io
import json
import random
import re
import string
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .common import ASSETS, MODEL, REVISION

LENGTHS = {"4k": 4096, "16k": 16384, "64k": 65536, "128k": 131072}
TRAIN_LENGTHS = {
    "2k": 2048,
    "4k": 4096,
    "8k": 8000,
}  # a QA prompt and its answer fit one 8,192-token training packet
BABILONG_TRAIN_LENGTHS = ("2k", "4k")
RULER = {
    "niah": dict(
        template="Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will quiz you about the "
        "{type_needle_v} afterwards.\n{context}\nWhat are all the special magic {type_needle_v} for {query} mentioned in the provided text?",
        answer_prefix=" The special magic {type_needle_v} for {query} mentioned in the provided text are",
    ),
    "variable_tracking": dict(
        template="Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{context}\nQuestion: Find all "
        "variables that are assigned the value {query} in the text above.",
        answer_prefix=" Answer: According to the chain(s) of variable assignment in the text above, {num_v} variables are assigned the "
        "value {query}, they are: ",
    ),
    "common_words_extraction": dict(
        template="Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that "
        "appear most often.\n{context}\nQuestion: What are the 10 most common words in the above list?",
        answer_prefix=" Answer: The top 10 words that appear most often in the list are:",
    ),
}
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
NEEDLE = "One of the special magic {type_needle_v} for {key} is: {value}."
GENERATE = {"one_shot": 32, "state": 32, "recurring": 120, "narrative": 64, "code": 64}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(raw, files):
    """Download every pinned source file not yet under ``raw`` and check its SHA-256."""
    from huggingface_hub import hf_hub_download

    for entry in files:
        target = raw / entry["local"]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            print("fetching", entry["local"], flush=True)
            if "hub_dataset" in entry:
                cached = hf_hub_download(
                    entry["hub_dataset"], entry["path"], repo_type="dataset", revision=entry["revision"]
                )
                target.write_bytes(Path(cached).read_bytes())
            else:
                url = f"https://raw.githubusercontent.com/{entry['github']}/{entry['revision']}/{entry['path']}"
                with urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "residual-memory-data/1.0"}), timeout=600
                ) as r:
                    target.write_bytes(r.read())
        if sha(target) != entry["sha256"]:
            raise ValueError(f"{entry['local']} differs from its pinned SHA-256")


class Encoder:
    def __init__(self):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))

    def __call__(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids


def middle_cut(ids, limit):
    """LongBench's truncation: keep the first and last halves of the budget."""
    if len(ids) <= limit:
        return ids
    half = limit // 2
    return ids[:half] + ids[len(ids) - (limit - half) :]


def fit(build, encode, budget, low=1, high=8):
    """The largest haystack count whose prompt stays within ``budget`` tokens (prompts grow with the count)."""
    while len(encode(build(high))) <= budget:
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        if len(encode(build(middle))) <= budget:
            low = middle
        else:
            high = middle
    return low


class Ruler:
    """RULER's synthetic generators, one seeded example at a time."""

    def __init__(self, raw, seed):
        read = lambda name: [
            w.strip() for w in (raw / "wonderwords" / name).read_text(encoding="utf-8").splitlines() if w.strip()
        ]
        nouns, adjectives, verbs = read("nounlist.txt"), read("adjectivelist.txt"), read("verblist.txt")
        self.keys = sorted(set(f"{a}-{n}" for a in adjectives for n in nouns))
        self.words = sorted(set(nouns + adjectives + verbs))
        self.rng = random.Random(seed)

    def number(self):
        return str(self.rng.randint(10**6, 10**7 - 1))

    def niah(self, haystack_kind):
        key, value = self.rng.choice(self.keys), self.number()
        needle = NEEDLE.format(type_needle_v="numbers", key=key, value=value)
        distractors = (
            [
                NEEDLE.format(type_needle_v="numbers", key=self.rng.choice(self.keys), value=self.number())
                for _ in range(1 << 16)
            ]
            if haystack_kind == "needle"
            else None
        )
        slot = self.rng.random()
        template = (
            RULER["niah"]["template"]
            .replace("Some", "A")
            .replace("are all", "is")
            .replace("are", "is")
            .replace("answers", "answer")
        )
        prefix = RULER["niah"]["answer_prefix"].replace("are", "is")

        def build(count):
            sentences = list([NOISE] * count if haystack_kind == "noise" else distractors[:count])
            sentences.insert(int(slot * (count + 1)), needle)
            return template.format(
                type_needle_v="number", context="\n".join(sentences), query=key
            ) + prefix.format(type_needle_v="number", query=key)

        return build, [value]

    def vt(self, hops=4):
        names = []
        while len(set(names)) < hops + 1:
            names.append("".join(self.rng.choices(string.ascii_uppercase, k=5)))
        names = list(dict.fromkeys(names))[: hops + 1]
        value = str(self.rng.randint(10000, 99999))
        chain = [f"VAR {names[0]} = {value}"] + [f"VAR {names[j + 1]} = VAR {names[j]} " for j in range(hops)]
        draws = [self.rng.random() for _ in chain]

        def build(count):
            sentences = [NOISE] * count
            for j, (position, link) in enumerate(zip(sorted(int(d * count) for d in draws), chain)):
                sentences.insert(position + j, link)
            context = "\n".join(sentences).replace(". \n", ".\n")
            spec = RULER["variable_tracking"]
            return spec["template"].format(context=context, query=value) + spec["answer_prefix"].format(
                num_v=hops + 1, query=value
            )

        return build, names

    def cwe(self, common=10, common_repeats=30, rare_repeats=3):
        order = self.rng.sample(self.words, len(self.words))
        seed = self.rng.random()

        def build(count):
            chosen = order[: common + count]
            listed = chosen[:common] * common_repeats + chosen[common:] * rare_repeats
            random.Random(seed).shuffle(listed)
            spec = RULER["common_words_extraction"]
            return (
                spec["template"].format(context=" ".join(f"{i + 1}. {word}" for i, word in enumerate(listed)))
                + spec["answer_prefix"]
            )

        return build, order[:common]


def ruler_examples(raw, encode, count, seed, lengths=LENGTHS):
    rows = []
    for task, kind in (
        ("ruler-niah-single", "niah:noise"),
        ("ruler-niah-multikey", "niah:needle"),
        ("ruler-vt", "vt"),
        ("ruler-cwe", "cwe"),
    ):
        for length, budget in lengths.items():
            generator = Ruler(raw, int(hashlib.sha256(f"{seed}:{task}:{length}".encode()).hexdigest()[:8], 16))
            for index in range(count):
                if kind.startswith("niah"):
                    build, answers = generator.niah(kind.split(":")[1])
                    family = "one_shot"
                elif kind == "vt":
                    build, answers = generator.vt()
                    family = "state"
                else:
                    build, answers = generator.cwe()
                    family = "recurring"
                n = fit(build, encode, budget - GENERATE[family])
                if kind == "niah:needle" and n >= (1 << 16) - 1:
                    raise ValueError("The distractor pool is too small for this length")
                rows.append(
                    dict(
                        task=task,
                        family=family,
                        length=length,
                        index=index,
                        prompt=build(n),
                        answers=answers,
                        metric="contains_all" if kind.startswith("niah") else "contains_share",
                        max_new_tokens=GENERATE[family],
                    )
                )
    return rows


def babilong_prompts(raw):
    """The DEFAULT_PROMPTS literal from BABILong's prompts.py, parsed without executing the file."""
    for node in ast.parse((raw / "babilong-prompts.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "DEFAULT_PROMPTS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("DEFAULT_PROMPTS not found")


def babilong_examples(raw, count, seed, folder="babilong", lengths=tuple(LENGTHS)):
    prompts = babilong_prompts(raw)
    rows = []
    for task in ("qa1", "qa2", "qa3"):
        for length in lengths:
            data = json.loads((raw / folder / task / f"{length}.json").read_text(encoding="utf-8"))
            p = prompts[task]
            for index in random.Random(f"{seed}:babilong:{task}:{length}").sample(range(len(data)), count):
                item = data[index]
                prompt = (
                    f"{p['instruction']}\n\n{p['examples']}\n\n{p['post_prompt']}\n\n<context>\n{item['input'].strip()}\n</context>\n\n"
                    f"Question: {item['question']}"
                ).strip() + "\nAnswer:"
                rows.append(
                    dict(
                        task=f"babilong-{task}",
                        family="state",
                        length=length,
                        index=index,
                        prompt=prompt,
                        answers=[item["target"]],
                        question=item["question"],
                        metric="babilong",
                        max_new_tokens=GENERATE["state"],
                    )
                )
    return rows


def narrativeqa_train_examples(raw, encode, count, seed, lengths=TRAIN_LENGTHS):
    folder = raw / "narrativeqa"
    with (folder / "summaries.csv").open(encoding="utf-8") as f:
        summaries = {r["document_id"]: r["summary"].strip() for r in csv.DictReader(f) if r["set"] == "train"}
    with (folder / "qaps.csv").open(encoding="utf-8") as f:
        questions = [r for r in csv.DictReader(f) if r["set"] == "train" and r["document_id"] in summaries]
    prompt = json.loads((raw / "longbench" / "dataset2prompt.json").read_text(encoding="utf-8"))["narrativeqa"]
    with zipfile.ZipFile(raw / "longbench" / "data.zip") as archive:
        held = {
            " ".join(json.loads(line)["input"].lower().split())
            for line in io.TextIOWrapper(archive.open("data/narrativeqa.jsonl"), encoding="utf-8")
        }
    documents = sorted(summaries)
    rows = []
    for length, budget in lengths.items():
        rng = random.Random(f"{seed}:narrativeqa:{length}")
        for index in range(count):
            item = rng.choice(questions)
            if " ".join(item["question"].lower().split()) in held:
                raise ValueError("A NarrativeQA train question is also a LongBench test question")
            others = [d for d in rng.sample(documents, len(documents)) if d != item["document_id"]]
            slot = rng.random()

            def build(n, item=item, others=others, slot=slot):
                parts = [summaries[d] for d in others[:n]]
                parts.insert(int(slot * (n + 1)), summaries[item["document_id"]])
                return prompt.format(context="\n\n".join(parts), input=item["question"].strip())

            n = fit(build, encode, budget - GENERATE["narrative"], low=0, high=1)
            rows.append(
                dict(
                    task="narrativeqa-train",
                    family="narrative",
                    length=length,
                    index=index,
                    prompt=build(n),
                    answers=[item["answer1"].strip(), item["answer2"].strip()],
                    metric="qa_f1",
                    max_new_tokens=GENERATE["narrative"],
                )
            )
    return rows


def longbench_examples(raw, count, seed):
    prompts = json.loads((raw / "longbench" / "dataset2prompt.json").read_text(encoding="utf-8"))
    rows = []
    with zipfile.ZipFile(raw / "longbench" / "data.zip") as archive:
        for task, family, metric in (
            ("narrativeqa", "narrative", "qa_f1"),
            ("lcc", "code", "code_sim"),
            ("repobench-p", "code", "code_sim"),
        ):
            data = [
                json.loads(line) for line in io.TextIOWrapper(archive.open(f"data/{task}.jsonl"), encoding="utf-8")
            ]
            for index in random.Random(f"{seed}:longbench:{task}").sample(range(len(data)), count):
                item = data[index]
                rows.append(
                    dict(
                        task=f"longbench-{task}",
                        family=family,
                        length="as-given",
                        index=index,
                        prompt=prompts[task].format(context=item["context"], input=item["input"]),
                        answers=list(item["answers"]),
                        metric=metric,
                        max_new_tokens=GENERATE[family],
                    )
                )
    return rows


def repobench_examples(raw, count, seed, levels=("8k", "32k", "64k", "128k")):
    import pyarrow.parquet as pq

    # only the prompt's columns, and only the sampled rows become Python objects (the files hold several GB of text)
    columns = ["repo_name", "file_path", "context", "import_statement", "cropped_code", "next_line", "level"]
    paths = sorted((raw / "repobench").glob("cross_file_first-*.parquet"))
    flat = [
        (f, i, level)
        for f, path in enumerate(paths)
        for i, level in enumerate(pq.read_table(path, columns=["level"]).column("level").to_pylist())
    ]
    chosen = {
        level: random.Random(f"{seed}:repobench:{level}").sample(pool, min(count, len(pool)))
        for level in levels
        for pool in [[n for n, (_, _, value) in enumerate(flat) if value == level]]
    }
    wanted = sorted({n for order in chosen.values() for n in order})
    items = {}
    for f, path in enumerate(paths):
        local = [n for n in wanted if flat[n][0] == f]
        if local:
            items.update(
                zip(local, pq.read_table(path, columns=columns).take([flat[n][1] for n in local]).to_pylist())
            )
    rows = []
    for level in levels:
        for index in chosen[level]:
            item = items[index]
            cross = f"# Repo Name: {item['repo_name']}\n" + "".join(
                f"# Path: {s['path']}\n{s['snippet']}\n\n" for s in item["context"]
            )
            in_file = f"# Path: {item['file_path']}\n{item['import_statement']}\n{item['cropped_code']}\n"
            rows.append(
                dict(
                    task="repobench-c",
                    family="code",
                    length=level,
                    index=index,
                    prompt=re.sub(r"\n{4,}", "\n\n", cross + in_file),
                    answers=[item["next_line"]],
                    metric="code_line",
                    max_new_tokens=GENERATE["code"],
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--raw", type=Path, required=True, help="where the pinned sources are (or will be) downloaded"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("suite", "qa"), default="suite")

    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Use a new output directory")
    pinned = json.loads((ASSETS / "downstream.json").read_text())
    spec = pinned["packages"][args.split]
    files = pinned["files"]
    if args.split == "suite":
        files = [x for x in files if not x["local"].startswith(("babilong-train/", "narrativeqa/"))]
    else:
        files = [x for x in files if not x["local"].startswith(("babilong/", "repobench/"))]
    fetch(args.raw, files)
    encode = Encoder()
    if args.split == "qa":
        rows = (
            ruler_examples(args.raw, encode, spec["per_cell"], spec["seed"], TRAIN_LENGTHS)
            + babilong_examples(args.raw, spec["per_cell"], spec["seed"], "babilong-train", BABILONG_TRAIN_LENGTHS)
            + narrativeqa_train_examples(args.raw, encode, spec["narrative"], spec["seed"])
        )
    else:
        rows = (
            ruler_examples(args.raw, encode, spec["per_cell"], spec["seed"])
            + babilong_examples(args.raw, spec["per_cell"], spec["seed"])
            + longbench_examples(args.raw, spec["longbench"], spec["seed"])
            + repobench_examples(args.raw, spec["per_cell"], spec["seed"])
        )
    terminate = "\n" if spec.get("terminate") else ""
    tokens, examples, offset = [], [], 0
    for number, row in enumerate(rows):
        prompt = middle_cut(encode(row["prompt"]), 131072 - row["max_new_tokens"])
        # code answers keep their indentation (the prompt ends on a newline); other answers follow the prefix after a
        # space. RULER's list answers expect every item (variables, common words); other tasks their first answer.
        gold = (
            ", ".join(row["answers"]) if row["metric"] in ("contains_all", "contains_share") else row["answers"][0]
        )
        answer = (
            encode(gold) if row["metric"] in ("code_line", "code_sim") else encode(" " + gold.strip() + terminate)
        )
        tokens += [prompt, answer]
        examples.append(
            dict(
                {k: v for k, v in row.items() if k != "prompt"},
                example_id=f"{row['task']}:{row['length']}:{row['index']}",
                number=number,
                prompt_start=offset,
                prompt_tokens=len(prompt),
                answer_start=offset + len(prompt),
                answer_tokens=len(answer),
            )
        )
        offset += len(prompt) + len(answer)
    if len({e["example_id"] for e in examples}) != len(examples):
        raise ValueError("Duplicate example ids")
    args.out.mkdir(parents=True)
    flat = np.concatenate([np.asarray(t, dtype=np.uint32) for t in tokens])
    np.save(args.out / "tokens.npy", flat, allow_pickle=False)
    with (args.out / "examples.jsonl").open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, sort_keys=True) + "\n")
    digest = sha(args.out / "tokens.npy")
    manifest = dict(
        split=args.split,
        **spec,
        built_examples=len(examples),
        built_prompt_tokens=int(sum(e["prompt_tokens"] for e in examples)),
        built_tokens_sha256=digest,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(
        f"{len(examples)} examples, {manifest['built_prompt_tokens']:,} prompt tokens;",
        "tokens identical to the paper's package"
        if digest == spec["tokens_sha256"]
        else "WARNING: tokens differ from the paper's package",
    )


if __name__ == "__main__":
    main()
