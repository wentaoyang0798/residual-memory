# Training and evaluation recipes

Run the commands from the repository root in the environment described in the [README](../README.md). Each command uses one GPU at most. Data preparation uses CPU. Run one writer per output directory.

## Inputs and checkpoints

The model and tokenizer are [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). The revision is fixed in `residual_memory/common.py`. The loader uses SDPA and BF16 weights. Memory operations and the backbone residual stream use FP32. The two optional published adapters use the backbone's native BF16 stream.

The compressed JSON manifests in `residual_memory/assets` contain public identifiers and token ranges. The training plan draws from PG-19, Python repositories at pinned revisions, Wikipedia revisions and passages, and StackExchange threads. The test folds use separate books, PyPI releases, Wikipedia revisions and threads. The development set has 32 streams. Keep it separate from the two 64-stream test folds. The loaders check the text or token digests of the long streams before appending them to the corpus.

- `data/downloads/` holds raw source caches. The model also uses the standard Hugging Face cache. Allow space for the raw datasets as well as model weights and checkpoints. Some downloads can be large.
- `data/train/` and the evaluation directories hold token arrays and indexes. Preparation skips completed streams. A checksum failure identifies a changed input. Check the pinned URL, tokenizer and cached file before retrying. Do not mix regenerated data with old scores.
- `data/weights/` holds shards of frozen short and long losses in FP16. A restart skips complete shards. If the backbone, tokenizer, episode plan or corpus changes, use a fresh data and results directory.
- `runs/STORE-SEED/5M.pt`, `10M.pt`, `15M.pt` and `20M.pt` contain the memory, learned interface and configuration. Loading recreates the frozen backbone separately. Each 20M run takes 197 optimizer updates on the supplied plan.
- `resume.pt` additionally holds AdamW moments, lane positions, live memory and raw prefixes. It is replaced atomically every ten updates and at milestones. Use milestone files for evaluation. Keep the restart file to continue training.
- `results/` holds reports and cached frozen references. Run evaluations sequentially if they share a reference directory. Use `--results` to change it and `--out` for the report. Reports contain scores, with no prompt or response text.

## Baseline settings

| Component | Setting |
|---|---|
| Training budget | 20,000,000 valid next-token targets per fit, seeds 0 and 1, identical episode order |
| Packet | 16 lanes × 32 segments × 256 inputs, with up to 256 raw prefix tokens per segment |
| Gradient horizon | Replay segments in reverse within one packet. Detach the state across optimizer updates. Reset lanes at episode boundaries. |
| Optimizer | AdamW, betas 0.9 and 0.999, epsilon 1e-8, weight decay 0, global gradient norm limit 1 |
| Learning rate | 0.0005 × min(1, valid targets / 100,000), no warmup or cooldown. Multiply by 0.3 for the linear address map and 80 for learned mixture logits. |
| Address | Input to layer 8 after normalization, linear map plus SwiGLU branch of hidden width 2,048, output width 5,120. Subtract the 308th largest coordinate, apply ReLU and L2-normalize. |
| Writer | Carry the last valid query to the next segment. The first token of an empty stream has no write key. |
| Reader | Layers 8–35, 32 independent head gates per layer, rank-21 contextual correction per layer. Start from the 28 scales in `residual_memory/assets/calibration.json`, derived from the uniform mixture on 88 copy passages and rescaled to RMS 0.10. |
| Matrix | 2,560 × 5,120 FP32. Mix unit-RMS inputs of all 36 layers with zero initial logits. No writer projection. Initial strength 0.3, retention 65,535/65,536, inverse covariance blocks of 8, ridge 0.03, chunks of 32 writes. |
| Archive | FIFO of 260,055 records. Each has 66 int16 indices, 66 uint8 magnitudes and a 32-bit token ID. Exact top-16 lookup. Initial sharpness 30 and threshold 0.85, learned as 30 × exp(20s) and 0.85 + 4t with zero offsets. |
| Trainable parameters | Matrix 40,002,342 and Archive 39,986,946 |
| Persistent bytes per stream | Matrix 52,551,692 and Archive 52,551,598. This excludes the common local window and transient training allocations. |

For every valid target, compute the frozen loss difference between a 256-token segment with up to 256 preceding tokens and a long window of 32,768 tokens advancing by 24,576. Exponentiate the difference, clip to [0.2, 5] and normalize within the packet. Multiply these weights by the memory model's next-token loss and sum.

Add 0.15 times the summed loss on selected distant repeats divided by max(64, selected count). A selected token has frozen long loss below 2 nats and short minus long loss above 2. It must be absent in the previous 512 inputs and have an earlier keyed occurrence in the same contiguous source within this packet. Source boundaries and padding carry no prediction loss.

## Table 1 · Copy test

```bash
python -m residual_memory.prepare development
python -m residual_memory.gates
```

The copy test fits its own head gates on the fitting half and scores the held-out half. It compares embeddings, layer 12, layer 24 and each layer's native attention value. The unrelated-source control rotates sources within a batch. This diagnostic is independent of the stored initialization constants used to train the memories.

## Table 2 · Document memory

The headline script covers both memories and sliding KV. Key tokens are selected with frozen local loss minus full attention loss above 2 nats and full loss below 2. Each history has 32 blocks of 128 targets. At the 384-token window boundary, keep the correct state, clear it, or use a paired document of the same domain and age. Each memory then writes the same 256-token local prefix. Pool targets within each domain over both folds, average seeds and give books, code, dialogue and Wikipedia equal weight.

The 2-bit sliding cache fits 2,278 tokens. Quantization groups of 64 use BF16 scales and offsets. Partial groups and any required position indices count toward the budget. The reported byte caps refer to persistent representations. The evaluation simulates rounding and materializes decoded tensors for attention.

Run the remaining three rows after preparing the two folds. Exact kNN-LM retains 10,254 keys from the input to the final feed-forward network with next-token IDs. It uses up to 1,024 neighbors, squared L2 distance, temperature 256 and interpolation weight 0.09.

```bash
python -m residual_memory.evaluate knn --out results/knn.json
python -m residual_memory.adapters
python -m residual_memory.evaluate delta-mem --out results/delta-mem.json
python -m residual_memory.evaluate lstmem --out results/lstmem.json
```

The optional adapter command requires Git. It downloads the pinned [delta-mem](https://github.com/declare-lab/delta-Mem) and [LSTMem](https://github.com/Longchentong/LSTMem) implementations and verifies adapter file hashes. Their evaluations import the downloaded code. Use these commands only if you trust those sources. The adapters use their released weights, native writes and a cleared historical KV cache at scoring time.

## Figure 3 · Scaling

Panels A, B and E use seed 0 at 20M targets on the development panel. The two-seed reports below are for Tables 3 and 4.

For A, compare the FP32 matrix and the archive with `grid`, which covers four cache policies at 16, 8, 4 and 2 bits. Two equal-storage matrix points fall outside this release. Appendix D.3 uses width 10,216 for BF16 and 19,136 for INT8. The rounding commands for panel E keep the width at 5,120 and measure a different comparison.

For B, restart each history exactly 512, 2,048, 8,192 or 32,768 tokens before each window and compare with continuous history on the same eight blocks per stream.

```bash
python -m residual_memory.prepare development
python -m residual_memory.evaluate grid --panel development --out results/grid.json
python -m residual_memory.evaluate grid --panel development --setting history --out results/grid-history.json
for store in matrix archive; do
    python -m residual_memory.evaluate runs/$store-0/20M.pt --panel development --out results/$store-dev-seed0.json
    python -m residual_memory.evaluate runs/$store-{0,1}/20M.pt --panel development --out results/$store-dev.json
    python -m residual_memory.evaluate runs/$store-0/20M.pt --panel development --setting history --out results/$store-history.json
done
```

For C, prepare and score the longer plan once. Training continues from the latest restart. Use both seeds through 40M and seed 0 for 60M and 80M.

```bash
python -m residual_memory.prepare train --millions 80
python -m residual_memory.score --millions 80
for store in matrix archive; do
    python -m residual_memory.train "$store" --seed 0 --millions 80
    python -m residual_memory.train "$store" --seed 1 --millions 40
    for m in 5 10 15 20 30 40; do
        python -m residual_memory.evaluate runs/$store-{0,1}/${m}M.pt --panel development --out results/$store-${m}M.json
    done
    for m in 60 80; do
        python -m residual_memory.evaluate runs/$store-0/${m}M.pt --panel development --out results/$store-${m}M.json
    done
done
```

For D and E, `BUDGETS` in `evaluate.py` gives the byte caps. For each cap the archive fits floor((bytes − 20,488) / 202) entries. Use `kv_tokens` in `caches.py` for the corresponding KV capacity. Retrain narrower matrices, round full-width matrices after each history segment for the precision curve and replay the same archive with a smaller FIFO. Use the seed-0 full-width results for the uncapped endpoint.

```bash
for w in 160 640 2560; do
    python -m residual_memory.train matrix-$w
    python -m residual_memory.evaluate runs/matrix-$w-0/20M.pt --panel development --out results/width-$w.json
done
for cap in matrix-4bit matrix-8bit matrix-16bit; do
    python -m residual_memory.evaluate runs/matrix-0/20M.pt --panel development --setting "$cap" --out results/$cap.json
done
for cap in width-160 width-640 width-2560 matrix-4bit matrix-8bit matrix-16bit; do
    python -m residual_memory.evaluate runs/archive-0/20M.pt --panel development --setting "$cap" --out results/archive-$cap.json
    python -m residual_memory.evaluate grid --panel development --setting "$cap" --out results/grid-$cap.json
done
```

## Table 3 · Module comparisons

The following commands cover the first three rows of Table 3A and all of 3B and 3C. Use both seeds at 20M targets and the development panel. For the full models, use `results/matrix-dev.json` and `results/archive-dev.json` from the Figure 3 commands. Subtract the second system's `scores.key.delta_local` and `scores.key.delta_empty` from the first system's corresponding values.

The last four rows of Table 3A used seed 0 only. Appendix F.6 describes the frozen map, linear-only map, fixed scales and reader without dynamic LoRA. This release omits those training variants.

```bash
for fit in matrix-previous matrix-current matrix-plain matrix-additive matrix-embedding matrix-uniform matrix-no-retrieval archive-previous archive-current archive-no-retrieval; do
    for seed in 0 1; do
        python -m residual_memory.train "$fit" --seed "$seed"
    done
    python -m residual_memory.evaluate runs/$fit-{0,1}/20M.pt --panel development --out results/$fit.json
done
for k in 4 64; do
    python -m residual_memory.evaluate runs/archive-{0,1}/20M.pt --panel development --setting top-$k --out results/top-$k.json
done
```

| Comparison | First | Second |
|---|---|---|
| Shift by one | previous | current |
| Carry across segments | baseline | previous |
| Preconditioning | matrix | matrix-plain |
| Prediction error | matrix-plain | matrix-additive |
| Learned values | matrix | matrix-embedding or matrix-uniform |
| Retrieval loss | baseline | no-retrieval |
| Neighbor count | archive | top-4 or top-64 |

Both within-segment key recipes omit the first write in each segment. The uniform mixture keeps zero learning rate while contributing to gradient clipping. Neighbor counts change only at evaluation.

## Table 4 · Transfer and QA

Build the 504-prompt suite and the independent 552-example QA training set. The source manifest pins RULER materials, BABILong, LongBench, RepoBench and NarrativeQA. The builder checks source hashes and reports the resulting token digest. Use new output directories when rebuilding.

```bash
python -m residual_memory.tasks --raw data/tasks --split suite --out data/suite
python -m residual_memory.tasks --raw data/tasks --split qa --out data/qa
python -m residual_memory.qa evaluate --out results/tasks-frozen.json
for store in matrix archive; do
    for seed in 0 1; do
        run=runs/$store-$seed
        python -m residual_memory.qa train "$store" --seed "$seed" --start "$run/20M.pt" --out "$run/text-qa.pt"
        python -m residual_memory.qa train "$store" --seed "$seed" --out "$run/qa-only.pt"
        for stage in 20M text-qa qa-only; do
            python -m residual_memory.qa evaluate --checkpoint "$run/$stage.pt" --out results/$store-$seed-$stage.json
        done
    done
    for stage in text-qa qa-only; do
        python -m residual_memory.evaluate runs/$store-{0,1}/$stage.pt --panel development --out results/$store-$stage-text.json
    done
done
```

Both QA conditions start fresh AdamW optimizers. The parameter groups and clipping match text training. Use a constant base rate of 0.0005, seed 123905 for prompt order, one example per lane, resets at packet start and loss only on gold answer tokens. Stop at the first whole packet reaching two million nonpadding inputs. The pinned schedule uses 30 updates, 2,004,080 inputs and 5,054 answer targets.

Average the two seeds' `table.memory` scores for each task. Recall uses the 36 prompts per task at 16k, 64k and 128k. Generation is greedy with the benchmark-specific limits. The frozen report includes the local window, full attention, BM25, question-aware SnapKV and 2-bit sliding KV. The 4-bit H2O row is outside the downstream suite in this release. The H2O results from `grid` measure next-token prediction.

For the last column, use `scores.key.delta_local` on the 32 development histories. This is the local window's loss minus the system's loss in nats per key token. Higher is better. For text-only models, use `results/matrix-dev.json` and `results/archive-dev.json` from the Figure 3 commands. The paper reports 2.677 and 3.351, respectively. For QA-only and text-to-QA models, use the corresponding `results/$store-$stage-text.json` files above.

## Table 5 · Paired vault recall

```bash
python -m residual_memory.prepare vault
for store in matrix archive; do
    for seed in 0 1; do
        python -m residual_memory.vault runs/$store-$seed/20M.pt --out results/vault-$store-$seed.json
    done
done
```

Each of 32 families has two versions with the target numbers exchanged. Test both queried records and both prompt wordings. The 128-record condition also varies the order of competing records. The exact-key and clean-value interventions replace only the read predicting the first digit. Both documents must pass. Average each rate across seeds and multiply by 100 for percentages.
