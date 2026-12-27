# Residual Memory

*Learning from Experience in Frozen Language Models* · Wentao Yang, 2026

[**Paper (PDF)**](docs/residual-memory.pdf) · [Checkpoints](https://github.com/wentaoyang0798/residual-memory/releases/tag/baselines-20m) · [Reproduce the results](#reproduce-the-results) · [Experiment guide](docs/reproduction.md) · [License](LICENSE)

**Can a frozen language model remember what it read thousands of tokens ago?**

We gave Qwen3-4B a long-term memory that updates as it reads. We trained only the memory module, using next-token prediction on ordinary text.

<p align="center">
  <img src="docs/figures/experience.png" width="520" alt="The model queries memory after reading ‘The coat was’. When ‘blue’ arrives, the model stores it under that query. Later, ‘The coat’s color was’ can retrieve ‘blue’.">
</p>

The model forms a query **before** it sees “blue” and uses that same query to store the color. This way, it can look up the color later using only the context it has at prediction time.

Each context paired with its continuation is an *experience*. **Residual Archive** keeps individual experiences and combines them at retrieval. **Residual Matrix** combines them as they arrive, updating a fixed-size matrix of weights.

## Results at 52.55 MB per stream

**Both memories achieved lower average loss than a 2-bit sliding KV cache on key tokens.** These are the tokens that the frozen model predicts much more confidently when it can see the full history.

<a href="docs/figures/scaling.png">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/figures/history.png">
    <img src="docs/figures/scaling.png" alt="Figure 3. With storage fixed at 52.55 MB, the Matrix and Archive gain more from longer histories than the sliding KV cache. Open the full graph for the storage precision and training curves.">
  </picture>
</a>

**Panel B shows where the gap opens up.** As the available history grows beyond 8,192 tokens, the sliding KV curves stay nearly flat. The Matrix and Archive both keep improving.

[Figure 3A–C](docs/residual-memory.pdf#page=7) shows gains over the local window on the development set. Higher is better, in nats saved per key token.

<details>
<summary>Exact results on 128 held-out histories (Table 2)</summary>

Each column measures the gain in nats per key token over a different baseline. We kept the visible text fixed and used the local window alone, cleared the earlier memory, or swapped in memory from another document in the same domain.

| System | Local | Cleared | Swapped |
|---|---:|---:|---:|
| Sliding KV (2-bit) | 2.045 | 2.045 | 1.912 |
| Residual Matrix | 2.747 | 1.865 | 1.978 |
| Residual Archive | **3.388** | **2.840** | **2.564** |

[Table 2](docs/residual-memory.pdf#page=6) covers 128 histories of 131,072 tokens each, with 47,056 key tokens among 524,288 prediction targets. We average two training seeds per memory and give equal weight to books, Python projects, Stack Exchange discussions and Wikipedia. The budget counts persistent memory beyond the local window. See the [evaluation protocol](docs/reproduction.md#table-2--document-memory).

</details>

<details>
<summary>Can the model recall an exact seven-digit number?</summary>

We hid a seven-digit number in passages of 16k–128k tokens. With the released checkpoints, the Matrix recovered it on 25 of 72 attempts and the Archive on 10 of 72. After further training on questions and answers, both reached 72 of 72.

When passages contained several competing pairs, the model had to recall which number went with a particular key. Even after that extra training, the Matrix succeeded on 0 of 72 attempts and the Archive on 1 of 72. See the [scores for every training condition](docs/residual-memory.pdf#page=21) and the [QA training instructions](docs/reproduction.md#table-4--transfer-and-qa).

</details>

## How it works

**One lookup serves 28 layers.** Layer 8 turns the current context into a query. The chosen store returns one vector, which each layer from 8 to 35 interprets through its own frozen value projection. A learned gate controls how strongly the memory influences each attention head.

[![Figure 1. The frozen Transformer is gray. The address map, contextual reader and writer are teal. Choose either the blue Matrix or the orange Archive.](docs/figures/architecture.png)](docs/figures/architecture.png)

The writer pairs each query with the next observation and commits the updates at the end of each 256-token segment.

- **Archive** stores a compressed key and the next token’s ID. A read returns a weighted average of the token embeddings for up to 16 matches.
- **Matrix** writes a mixture of the next token’s hidden states into a weight matrix. A read takes one matrix–vector product, regardless of how much text the model has seen.

## How much history fits?

At 52.55 MB, the Archive holds **260,055 context–token pairs** and a 2-bit sliding KV cache holds **2,278 tokens**. Each Archive record is lossy, so we measure both capacity (left) and the resulting prediction gain (right).

<p align="center">
  <a href="docs/figures/storage.png"><img src="docs/figures/storage.png" width="650" alt="Figure 3D compares Archive and KV capacity as storage increases. Figure 3E shows the resulting prediction gains for both memories and sliding KV caches."></a>
</p>

At 7.50 MB, the Archive retained **90.4% of its full-budget gain** over the local window. These curves use one training seed on the development set. See [Figure 3D–E](docs/residual-memory.pdf#page=7).

## Reproduce the results

[Evaluate the released checkpoints](#evaluate-the-released-checkpoints) or [train both memories from scratch](#train-both-memories-from-scratch). Both paths reproduce the [Table 2 comparison](docs/residual-memory.pdf#page=6) with a 2-bit sliding KV cache. The [scaling guide](docs/reproduction.md#figure-3--scaling) covers the plots in Figure 3.

### Set up the environment

The experiments use Linux, Python 3.12, one 80 GB H100 and internet access to the model and data sources. The unit tests run on CPU with tiny random models. From the repository root, create an isolated environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[test]'
python -m pytest -q
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
```

### Evaluate the released checkpoints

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

### Train both memories from scratch

```bash
bash reproduce.sh
```

The script downloads and tokenizes the sources, computes frozen training losses once, trains both memories from initialization for seeds 0 and 1, then evaluates both stores and a byte-matched 2-bit sliding KV cache. It runs the four fits sequentially. The backbone stays frozen. No trained memory checkpoint or separate experiment repository is needed.

### Check your results

Read `scores.key` in `results/matrix.json`, `results/archive.json` and `results/kv.json`. Expand [Exact results on 128 held-out histories](#results-at-5255-mb-per-stream). The Local, Cleared and Swapped columns correspond to `delta_local`, `delta_empty` and `delta_foreign`, respectively. The JSON files also report absolute losses, scores on all tokens and non-key tokens, domain breakdowns and counts. GPU kernels and floating-point rounding can change the selected tokens and scores slightly.

<details>
<summary>Train and evaluate a single model</summary>

```bash
python -m residual_memory.prepare train
python -m residual_memory.score
python -m residual_memory.train matrix --seed 0
python -m residual_memory.prepare fold1 fold2
python -m residual_memory.evaluate runs/matrix-0/20M.pt --out results/matrix-0.json
```

Use `archive` in place of `matrix` for the other store. Preparation and frozen scores are shared. Repeat the same training command to resume. A single seed gives a single-run estimate.

</details>

The [reproduction guide](docs/reproduction.md) covers the headline comparison in Table 2 and selected additional experiments. It lists which results in Figure 3 and Tables 3 and 4 require experiments outside this release.

## License and data

The source code, paper and baseline memory weights are source-available under [MITNC-1.0](LICENSE). Section 2 contains the Anthropic exclusion.

The repository includes public source identifiers, episode boundaries, checksums and 28 gate initialization constants. The frozen backbone, datasets and optional third-party adapters come from their original publishers and remain subject to their own terms.

### Why this license?

This research was made possible by independent access to AI-assisted research tools. Had the [restrictions announced by Anthropic](https://www.anthropic.com/news/expanding-safeguards-ai-research) on December 18, 2026, been universally adopted, this work would have been substantially more difficult, if not impossible.

I believe that organizations seeking to benefit from independent research should preserve the conditions that make such research possible.

My licensing decision reflects this principle of reciprocity.

I intend to remove the Anthropic exclusion and fully open-source both the repository and the paper in six months.

*Wentao Yang, December 25, 2026*
