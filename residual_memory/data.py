"""Memory-mapped token streams and synchronous episode packing."""

import json
import math
from pathlib import Path

import numpy as np
import torch


class Corpus:
    def __init__(self, root):
        self.root = Path(root)
        self.records = {}
        for line in (self.root / "index.jsonl").read_text().splitlines():
            row = json.loads(line)
            self.records[row["id"]] = row
        self._arrays = {}

    def tokens(self, stream_id):
        row = self.records[stream_id]
        if row["domain"] not in self._arrays:
            self._arrays[row["domain"]] = np.memmap(self.root / f"{row['domain']}.bin", dtype=np.uint32, mode="r")
        return self._arrays[row["domain"]][row["offset"] : row["offset"] + row["tokens"]]


class CorpusWriter:
    """Appends streams to ``<domain>.bin`` and ``index.jsonl``; streams already present are skipped on restart."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "index.jsonl"
        self.done = {}
        if self.index.exists():
            for line in self.index.read_text().splitlines():
                row = json.loads(line)
                self.done[row["id"]] = row

    def add(self, stream_id, domain, split, tokens):
        if stream_id in self.done:
            return self.done[stream_id]
        path = self.root / f"{domain}.bin"
        offset = path.stat().st_size // 4 if path.exists() else 0
        with open(path, "ab") as f:
            f.write(np.ascontiguousarray(tokens, dtype="<u4").tobytes())
        row = dict(id=stream_id, domain=domain, split=split, offset=offset, tokens=int(len(tokens)))
        with open(self.index, "a") as f:
            f.write(json.dumps(row) + "\n")
        self.done[stream_id] = row
        return row


def episode_arrays(corpus, episode):
    """Inputs and targets of one episode; the last input of every unit has no target (-100)."""
    inputs, targets = [], []
    for sid, start, n in episode["units"]:
        tokens = np.asarray(corpus.tokens(sid)[start : start + n + 1], dtype=np.int64)
        if len(tokens) != n + 1:
            raise ValueError(f"Truncated input in {sid}")
        inputs.append(tokens)
        targets.append(np.concatenate((tokens[1:], [-100])))
    return np.concatenate(inputs), np.concatenate(targets)


def run_starts(episode):
    """For every input position of an episode, the first position of its contiguous same-source run."""
    starts, offset, run = [], 0, 0
    previous = None
    for stream, start, targets in episode["units"]:
        length = targets + 1
        if previous is None or previous != (stream, start):
            run = offset
        starts.append(np.full(length, run, dtype=np.int64))
        offset += length
        previous = (stream, start + length)
    return np.concatenate(starts)


def episode_targets(episode):
    return sum(u[2] for u in episode["units"])


class LaneBatcher:
    """Packets of ``segments`` x ``batch`` x ``window`` tokens from a list of episodes, bucket by bucket."""

    def __init__(self, corpus, episodes, *, batch=16, window=256, segments=32):
        self.corpus, self.batch, self.window, self.segments = corpus, batch, window, segments
        self.episodes = {e["id"]: e for e in episodes}
        self.buckets = sorted({e["bucket"] for e in episodes})
        self.queues = {b: [e["id"] for e in episodes if e["bucket"] == b] for b in self.buckets}
        self.bucket_index, self.position = 0, 0
        self.lanes = [None] * batch  # per lane: [episode id, input offset] or None
        self.targets = self.inputs = 0
        self._cache = {}

    @property
    def bucket(self):
        return self.buckets[self.bucket_index]

    @property
    def at_barrier(self):
        return self.position == len(self.queues[self.bucket]) and not any(self.lanes)

    @property
    def exhausted(self):
        return self.at_barrier and self.bucket_index == len(self.buckets) - 1

    def advance_bucket(self):
        if not self.at_barrier or self.exhausted:
            raise ValueError("Not at a bucket barrier")
        self.bucket_index, self.position = self.bucket_index + 1, 0

    def state_dict(self):
        return dict(
            bucket_index=self.bucket_index,
            position=self.position,
            lanes=[None if l is None else list(l) for l in self.lanes],
            targets=self.targets,
            inputs=self.inputs,
        )

    def load_state_dict(self, state):
        self.bucket_index, self.position = state["bucket_index"], state["position"]
        self.lanes = [None if l is None else list(l) for l in state["lanes"]]
        self.targets, self.inputs = state["targets"], state["inputs"]

    def _arrays(self, eid):
        if eid not in self._cache:
            if len(self._cache) > 2 * self.batch:
                self._cache.pop(next(iter(self._cache)))
            self._cache[eid] = episode_arrays(self.corpus, self.episodes[eid])
        return self._cache[eid]

    def next(self, max_targets=None):
        """The next packet; ``max_targets`` caps its targets (a lane pauses at the target that would exceed it)."""
        S, B, T = self.segments, self.batch, self.window
        x = torch.zeros(S, B, T, dtype=torch.long)
        y = torch.full_like(x, -100)
        mask = torch.zeros(S, B, T, dtype=torch.bool)
        resets = torch.zeros(S, B, dtype=torch.bool)
        after = torch.zeros(S, B, dtype=torch.bool)
        chunks = []
        budget = math.inf if max_targets is None else max_targets
        queue = self.queues[self.bucket]
        for s in range(S):
            for lane in range(B):
                if self.lanes[lane] is None and budget > 0 and self.position < len(queue):
                    self.lanes[lane] = [queue[self.position], 0]
                    self.position += 1
                    resets[s, lane] = True
                if self.lanes[lane] is None:
                    continue
                eid, start = self.lanes[lane]
                inputs, targets = self._arrays(eid)
                available = min(T, len(inputs) - start)
                valid = targets[start : start + available] != -100
                take = available if valid.sum() <= budget else int(np.flatnonzero(valid)[int(budget)])
                if take == 0:
                    continue
                count = int(valid[:take].sum())
                x[s, lane, :take] = torch.from_numpy(inputs[start : start + take])
                y[s, lane, :take] = torch.from_numpy(targets[start : start + take])
                mask[s, lane, :take] = True
                chunks.append(dict(segment=s, lane=lane, episode=eid, start=start, length=take))
                self.lanes[lane][1] = start + take
                self.inputs += take
                self.targets += count
                budget -= count
                if start + take == len(inputs):
                    self.lanes[lane] = None
                    after[s, lane] = True
            if self.at_barrier:
                break
        return dict(
            inputs=x,
            targets=y,
            mask=mask,
            resets=resets,
            resets_after=after,
            chunks=chunks,
            num_targets=int((y != -100).sum()),
            num_inputs=int(mask.sum()),
        )
