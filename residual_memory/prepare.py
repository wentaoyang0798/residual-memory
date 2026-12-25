"""Build the training corpus and the two independent evaluation folds from public sources."""

import argparse
import gzip
import hashlib
import io
import json
import re
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .common import episodes, load_tokenizer, manifest
from .data import CorpusWriter

SEPARATOR = "\n\n"
USER_AGENT = "residual-memory-data/1.0"


def _get(url, cache, retries=5):
    cache = Path(cache)
    path = cache / hashlib.sha256(url.encode()).hexdigest()
    if path.exists():
        return path.read_bytes()
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            break
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.rename(path)
    return data


def _hub_file(dataset, filename, revision, cache):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        dataset, filename, repo_type="dataset", revision=revision, cache_dir=str(Path(cache) / "hub")
    )


def book_parts(record, cache):
    raw = _get(record["source"]["url"], cache)
    return [
        io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8").read()
    ]  # universal newlines, as text mode reads it


def code_parts(record, cache):
    source = record["source"]
    raw = _get(f"https://codeload.github.com/{source['repo']}/tar.gz/{source['revision']}", cache)
    wanted, files = set(record["parts"]), {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for member in tar:
            path = member.name.split("/", 1)[1] if "/" in member.name else ""
            if member.isfile() and path in wanted:
                files[path] = tar.extractfile(member).read().decode("utf-8")
    return [files[p] for p in record["parts"]]


def dialogue_parts(record, cache):
    source = record["source"]
    path = _hub_file(source["dataset"], source["file"], source["revision"], cache)
    wanted, texts = set(record["parts"]), {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item["id"] in wanted and item["id"] not in texts:
                texts[item["id"]] = item["text"]
                if len(texts) == len(wanted):
                    break
    return [texts[i] for i in record["parts"]]


def wikipedia_parts(record, cache):
    texts = {}
    revisions = record["parts"]
    for start in range(0, len(revisions), 8):
        query = dict(
            action="query",
            format="json",
            formatversion=2,
            prop="revisions",
            rvprop="ids|content",
            rvslots="main",
            revids="|".join(str(r) for r in revisions[start : start + 8]),
        )
        data = json.loads(_get("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(query), cache))
        for page in data["query"]["pages"]:
            for revision in page.get("revisions", []):
                texts[revision["revid"]] = revision["slots"]["main"]["content"]
    return [texts[r] for r in revisions]


FETCH = dict(books=book_parts, code=code_parts, dialogue=dialogue_parts, wikipedia=wikipedia_parts)


def tokenize_parts(parts, tokenizer):
    separator = tokenizer.encode(SEPARATOR, add_special_tokens=False)
    ids = []
    for i, text in enumerate(parts):
        if i:
            ids.extend(separator)
        ids.extend(tokenizer.encode(text, add_special_tokens=False))
    return SEPARATOR.join(parts), np.asarray(ids, dtype=np.uint32)


def passage_streams(manifest, cache, tokenizer):
    """Yield (stream id, text, tokens) for the independent Wikipedia passages listed in ``manifest``."""
    import pyarrow.parquet as pq

    wanted = {page: ranges for page, ranges in manifest["pages"]}
    for filename in manifest["files"]:
        path = _hub_file(manifest["dataset"], filename, manifest["revision"], cache)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["id", "text"]):
            for item in batch.to_pylist():
                page = int(item["id"])
                for start, end in wanted.pop(page, []):
                    text = item["text"][start:end]
                    yield (
                        f"passage-{page}-{start}",
                        text,
                        np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.uint32),
                    )
    if wanted:
        raise ValueError(f"{len(wanted)} listed passage pages were not found")


def start_of(texts, characters=8 * 165000):
    """The first texts, up to more characters than a group can use."""
    out, have = [], 0
    for text in texts:
        if have >= characters:
            break
        out.append(text[:characters])
        have += len(out[-1])
    return out


def package_parts(source, cache):
    data = _get(source["url"], cache)
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError("Package digest mismatch")
    texts = {}
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            texts = {n: z.read(n) for n in z.namelist() if n.endswith(".py")}
    else:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".py") and member.size < 2_000_000:
                    texts[member.name.split("/", 1)[-1]] = tar.extractfile(member).read()
    texts = {n: t.decode("utf-8", "ignore").replace("\r\n", "\n") for n, t in texts.items()}
    return source_files(texts)


def source_files(texts):
    """Python files without vendored copies or leading licence comments; package files come before tests and examples."""
    names = [n for n in texts if not re.search(r"vendor|extern|third_party", n)]
    names.sort(key=lambda n: (bool(re.search(r"(^|/)(tests?|examples?|docs?|benchmarks?)(/|_|\.)", n)), n))
    out = []
    for name in names:
        block = re.match(r"(?:[ \t]*#.*\n|[ \t]*\n)*", texts[name]).group()
        text = texts[name][len(block) :] if re.search("licen[cs]e|copyright", block, re.I) else texts[name]
        if len(text) > 400:
            out.append(text)
    return out


def evaluation_parts(row, cache):
    source = row["source"]
    domain = row["domain"]
    if domain == "wikipedia":
        return [p for t in wikipedia_parts(source, cache) for p in re.split(r"\n\s*\n", t) if p.strip()]
    if domain == "dialogue":
        dataset, rest = source["url"].split("/datasets/")[1].split("/resolve/")
        revision, filename = rest.split("/", 1)
        item = dict(source=dict(dataset=dataset, revision=revision, file=filename), parts=row["threads"])
        return start_of(dialogue_parts(item, cache))
    if domain == "books":
        return start_of(book_parts(row, cache))
    return start_of(package_parts(source, cache))


def evaluation_tokens(row, cache, tokenizer):
    """Use only the selected source units in manifest order, stopping at the pinned prefix."""
    ids = []
    sep = tokenizer.encode(SEPARATOR, add_special_tokens=False)
    for i, part in enumerate(evaluation_parts(row, cache)):
        if i in row.get("skip", ()):
            continue
        if ids:
            ids.extend(sep)
        ids.extend(tokenizer.encode(part, add_special_tokens=False))
        if len(ids) >= row["tokens"]:
            break
    tokens = np.asarray(ids[: row["tokens"]], dtype="<u4")
    if hashlib.sha256(tokens.tobytes()).hexdigest() != row["tokens_sha256"]:
        raise ValueError(f"Unexpected token digest for {row['id']}. Check tokenizer and source data.")
    return tokens


def prepare(data, name, millions, tokenizer):
    cache = data / "downloads"
    writer = CorpusWriter(data / name)
    spec = manifest(name)
    needed = None
    if name == "train":
        needed = {sid for e in episodes(millions) for sid, _, _ in e["units"]}
    for row in spec["streams"]:
        sid, domain = row["id"], row["domain"]
        if sid in writer.done or (needed is not None and sid not in needed):
            continue
        print(name, sid, flush=True)
        if "tokens_sha256" in row:
            ids = evaluation_tokens(row, cache, tokenizer)
        else:
            text, ids = tokenize_parts(FETCH[domain](row, cache), tokenizer)
            if hashlib.sha256(text.encode()).hexdigest() != row["sha256"] or len(ids) != row["tokens"]:
                raise ValueError(f"Source text or tokenizer changed for {sid}")
        writer.add(sid, domain, name, ids)
    if needed is not None:
        passages = spec["passages"]
        missing = needed - writer.done.keys()
        if missing:
            passages["pages"] = [
                [i, [[s, t] for s, t in ranges if f"passage-{i}-{s}" in missing]]
                for i, ranges in passages["pages"]
            ]
            passages["pages"] = [p for p in passages["pages"] if p[1]]
            for sid, _, ids in passage_streams(passages, cache, tokenizer):
                writer.add(sid, "passages", name, ids)
        if needed - writer.done.keys():
            raise ValueError("Incomplete training corpus")
    print(name, len(writer.done), "streams ready", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=["train", "development", "fold1", "fold2", "vault"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--millions", type=int, choices=[20, 40, 80], default=20)
    args = parser.parse_args()
    tokenizer = load_tokenizer()
    for name in args.splits:
        prepare(args.data, name, args.millions, tokenizer)


if __name__ == "__main__":
    main()
