"""Paired seven-digit retrieval tasks. Each twin swaps the two queried numbers."""

import functools
import hashlib
from dataclasses import dataclass

import numpy as np

SLOT, SUFFIX, DIGITS = 32, 240, 7
RECORD = "The vault number of {key} is {value}."
QUESTION = "Question: What is the vault number of {key}? Reply with the seven digits only.\nAnswer: "
PADS = [
    "Noted.",
    "All was well.",
    "The day was calm.",
    "Rain fell over the hills.",
    "The road was quiet that evening.",
    "A light stayed on in the hall.",
    "Someone had left the window open again.",
    "The clock in the corner kept slow and steady time.",
    "Nobody was in a hurry to finish the long meal that night.",
]


def stream(seed, *labels):
    """An independent random stream per (seed, labels)."""
    digest = hashlib.sha256(repr((seed, *labels)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


class Filler:
    """Neutral text: documents as token arrays. ``take`` returns consecutive tokens of one document, or of several if
    none is long enough."""

    def __init__(self, documents):
        self.documents = [np.asarray(d, dtype=np.int64) for d in documents if len(d)]
        if not self.documents:
            raise ValueError("No neutral text")

    def take(self, rng, count):
        long = [d for d in self.documents if len(d) >= count]
        if long:
            d = long[rng.integers(len(long))]
            start = int(rng.integers(len(d) - count + 1))
            return d[start : start + count].copy()
        parts, have = [], 0
        while have < count:
            parts.append(self.documents[rng.integers(len(self.documents))])
            have += len(parts[-1])
        return np.concatenate(parts)[:count]


@dataclass
class Document:
    load: int
    history: np.ndarray
    positions: list
    gold: list
    prompts: list


class Renderer:
    def __init__(self, tokenizer, adjectives, nouns):
        self.encode = functools.lru_cache(65536)(lambda s: tuple(tokenizer.encode(s, add_special_tokens=False)))
        self.decode = tokenizer.decode
        self.digit = [self._one(str(d)) for d in range(10)]
        self.space, self.newline = self._one(" "), self._one("\n")
        # An adjective can also start a line or follow a bracket; a noun always follows a space. Every key is two tokens.
        plain = lambda words: {
            w
            for w in words
            if w.isascii() and w.isalpha() and w.islower() and len(w) > 2 and len(self.encode(" " + w)) == 1
        }
        nouns = sorted(plain(nouns))
        adjectives = sorted(
            w
            for w in plain(adjectives) - set(nouns)
            if len(self.encode(w)) == 1 and len(self.encode("[" + w)) == 2
        )
        self.words = {}
        for kind, words in (("adjective", adjectives), ("noun", nouns)):
            order = stream(0, "vocabulary", kind).permutation(len(words))
            self.words[kind] = [words[i] for i in order[1::3]]
        self.pads = {}
        for pad in PADS:
            self.pads.setdefault(len(self.encode(" " + pad)), pad)

    def _one(self, text):
        ids = self.encode(text)
        if len(ids) != 1:
            raise ValueError(f"{text!r} is not one token")
        return ids[0]

    def keys(self, rng, count):
        a, n = self.words["adjective"], self.words["noun"]
        if count > len(a) * len(n):
            raise ValueError("Not enough key words")
        return [f"{a[i // len(n)]} {n[i % len(n)]}" for i in rng.choice(len(a) * len(n), count, replace=False)]

    @staticmethod
    def values(rng, count):
        """Distinct seven-digit values; the first two start with different digits."""
        while True:
            out = [str(v) for v in rng.integers(10 ** (DIGITS - 1), 10**DIGITS, count)]
            if len(set(out)) == count and (count < 2 or out[0][0] != out[1][0]):
                return out

    def digits(self, value):
        return np.array([self.digit[int(c)] for c in value], dtype=np.int64)

    def slot(self, template, *, operand="value", **fields):
        """One statement as exactly SLOT tokens, and the offset of the first digit of ``operand`` (None without one)."""
        line = "\n" + template.format(**fields)
        for text in self._padded(line):
            ids = self.encode(text)
            if len(ids) == SLOT:
                value = fields.get(operand)
                if value is None or "{" + operand + "}" not in template:
                    return np.array(ids, dtype=np.int64), None
                want = (self.space, *self.digits(value).tolist())
                starts = [i for i in range(SLOT - DIGITS) if ids[i : i + DIGITS + 1] == want]
                if len(starts) != 1 or self.decode(list(ids)) != text:
                    raise ValueError(f"Ambiguous value tokens in {text!r}")
                return np.array(ids, dtype=np.int64), starts[0] + 1
        raise ValueError(f"Cannot fit {line!r} in {SLOT} tokens")

    def _padded(self, line):
        """Candidate texts: the line, then pads from a depth-first search over their token counts, then a newline."""
        base = len(self.encode(line))
        for extra in (0, 1):  # a final period merges with the newline; other endings cost one token
            stack = [(SLOT - base - extra, ())]
            while stack:
                rest, used = stack.pop()
                if rest == 0:
                    yield line + "".join(" " + self.pads[n] for n in used) + "\n"
                elif rest > 0:
                    stack += [(rest - n, used + (n,)) for n in sorted(self.pads) if n not in used]

    def suffix(self, filler, question, cue=""):
        tail = self.encode("\n" + question + cue)
        if tail[-1] != self.space:
            raise ValueError("A question must end with the space before the answer")
        return np.concatenate([filler[: SUFFIX - len(tail)], np.array(tail, dtype=np.int64)])


def documents(renderer, filler, index):
    rng = stream(12401, "diagnosis", index)
    base = filler.take(rng, 16128)
    tail = filler.take(rng, SUFFIX)
    # Keep the next random draw at the same offset as the benchmark.
    filler.take(rng, 16384)
    keys = renderer.keys(rng, 128)
    numbers = renderer.values(rng, 128)
    targets = range(232, 280)
    a = int(rng.choice([s for s in targets if s % 8 // 2 == index % 4]))
    b = int(rng.choice([s for s in targets if s != a]))
    before, after = (rng.permutation(list(r))[:126].tolist() for r in (range(32, 224), range(288, 480)))
    prompts = [
        [
            renderer.suffix(tail, QUESTION.format(key=key), cue.format(key=key))
            for cue in ("", RECORD.split("{value}")[0])
        ]
        for key in keys[:2]
    ]
    for rivals in ([], before, after):
        neutral = base.copy()
        if rivals == after:
            for i, j in zip(before, after):
                neutral[i * SLOT : (i + 1) * SLOT] = base[j * SLOT : (j + 1) * SLOT]
        for swap in (False, True):
            values = numbers.copy()
            if swap:
                values[0], values[1] = values[1], values[0]
            text = neutral.copy()
            positions = []
            for key, number, slot in zip(keys, values, [a, b] + rivals):
                ids, offset = renderer.slot(RECORD, key=key, value=number)
                text[slot * SLOT : (slot + 1) * SLOT] = ids
                positions.append(slot * SLOT + offset)
            yield Document(len(positions), text, positions[:2], values[:2], prompts)
