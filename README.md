# Residual Memory

[Paper (PDF)](docs/residual-memory.pdf) · [Baseline weights](https://github.com/wentaoyang0798/residual-memory/releases/tag/baselines-20m) · [Reproduction guide](docs/reproduction.md) · [MITNC-1.0 license](LICENSE)

Wentao Yang, *Residual Memory: Learning from Experience in Frozen Language Models* (2026 preprint).

Train an online memory for a frozen Qwen3-4B-Instruct-2507. The query at one token becomes the write key for the next observed token. **Residual Matrix** updates a fixed-size matrix of associations. **Residual Archive** keeps individual sparse keys and token IDs. Both use a single lookup and inject the result through layers 8–35.

## Set up the environment

Use Linux, Python 3.12, an 80 GB H100, a CUDA build of PyTorch and internet access to the public model and data sources. Run from the repository root. The following commands use an isolated environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[test]'
python -m pytest -q
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
```

## Evaluate the baseline weights

The [Table 2 checkpoints](https://github.com/wentaoyang0798/residual-memory/releases/tag/baselines-20m) contain the learned memory parameters for both architectures, each trained on 20 million next-token targets with seeds 0 and 1. Each file is about 160 MB. The loader fetches the [frozen Qwen backbone](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) separately.

Download the release assets into `runs/baselines/` using the GitHub CLI or the release page. The following commands verify the downloads, prepare the two evaluation folds and average the two seeds for each store.

```bash
gh release download baselines-20m --repo wentaoyang0798/residual-memory --dir runs/baselines
(cd runs/baselines && sha256sum -c SHA256SUMS)
python -m residual_memory.prepare fold1 fold2
for store in matrix archive; do
    python -m residual_memory.evaluate "runs/baselines/$store-0-20M.pt" "runs/baselines/$store-1-20M.pt" \
        --out "results/$store.json"
done
python -m residual_memory.evaluate kv --out results/kv.json
```

These are the text-trained checkpoints before QA training. To continue with [QA training](docs/reproduction.md), pass the matching checkpoint to `--start`. Resuming the original text training requires a separate restart file with optimizer and stream state.

## Reproduce the comparison from initialization

```bash
bash reproduce.sh
```

The script downloads and tokenizes the sources, computes frozen training losses once, trains both memories from initialization for seeds 0 and 1, then evaluates both stores and a byte-matched 2-bit sliding KV cache. It runs the four fits sequentially. The backbone stays frozen. No trained memory checkpoint or separate experiment repository is needed. The tests use random tiny models and can run on CPU without downloading weights.

## Compare results

Both workflows write `scores.key` in `results/matrix.json`, `results/archive.json` and `results/kv.json`. These are the paper's reference values in nats saved per key token. Larger is better.

| System | Local minus own | Empty minus own | Foreign minus own |
|---|---:|---:|---:|
| Sliding KV, 2-bit | 2.045 | 2.045 | 1.912 |
| Residual Matrix | 2.747 | 1.865 | 1.978 |
| Residual Archive | 3.388 | 2.840 | 2.564 |

The evaluation pools 524,288 targets from 128 histories, including 47,056 key tokens in the reference run. Each domain receives equal weight. The JSON files also give all-token and non-key-token scores, absolute losses, domain breakdowns and counts. GPU kernels and floating-point rounding can change the selected tokens and final scores slightly.

## Train one model

```bash
python -m residual_memory.prepare train
python -m residual_memory.score
python -m residual_memory.train matrix --seed 0
python -m residual_memory.prepare fold1 fold2
python -m residual_memory.evaluate runs/matrix-0/20M.pt --out results/matrix-0.json
```

Use `archive` in place of `matrix` for the other store. Preparation and frozen scores are shared. Repeat the same training command to resume. A single seed gives a single-run estimate.

[Training settings and main-text recipes](docs/reproduction.md) covers the data, objective, checkpoint format, other baselines, scaling curves, module comparisons, downstream training, copy test and paired recall diagnostic.

## License and data

The source code, paper and baseline memory weights are source-available under [MITNC-1.0](LICENSE). Section 2 contains the Anthropic exclusion.

The repository includes public source identifiers, episode boundaries, checksums and 28 gate initialization constants. The frozen backbone, datasets and optional third-party adapters come from their original publishers and remain subject to their own terms.

### Why this license?

This research was made possible by independent access to AI-assisted research tools. Had the [restrictions announced by Anthropic](https://www.anthropic.com/news/expanding-safeguards-ai-research) on December 18, 2026, been universally adopted, this work would have been substantially more difficult, if not impossible.

We believe that organizations seeking to benefit from independent research should preserve the conditions that make such research possible.

Our licensing decision reflects this principle of reciprocity.

I intend to remove the Anthropic exclusion and fully open-source both the repository and the paper in six months.

*Wentao Yang, December 25, 2026*
