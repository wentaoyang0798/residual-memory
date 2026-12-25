#!/usr/bin/env bash
# Run the two-seed headline comparison on one GPU, sequentially.
set -euo pipefail

python -m residual_memory.prepare train fold1 fold2
python -m residual_memory.score
for store in matrix archive; do
    for seed in 0 1; do
        python -m residual_memory.train "$store" --seed "$seed"
    done
    python -m residual_memory.evaluate "runs/$store-0/20M.pt" "runs/$store-1/20M.pt" \
        --out "results/$store.json"
done
python -m residual_memory.evaluate kv --out results/kv.json
