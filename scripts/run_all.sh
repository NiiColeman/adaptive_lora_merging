#!/usr/bin/env bash
# All runs of one setup: each benchmark with seeds 1, 10 and 42, one after the other.
#
#   scripts/run_all.sh [name [key=value ...]]
#   DATASETS="domainnet" scripts/run_all.sh main      # other configs (default: pacs officehome)
#
# Writes results/<name>/<dataset>/seed<N>/{results.json,train.log} (default name: main);
# key=value pairs override the configs. Finished runs are skipped. GPU=<index> picks the GPU and
# MEM_GB=<GiB> caps the memory PyTorch may use on it.
set -uf  # no globbing: overrides may contain [ ]
cd "$(dirname "$0")/.."
name=${1:-main}
overrides=()
for kv in "${@:2}"; do overrides+=(--set "$kv"); done

for dataset in ${DATASETS:-pacs officehome}; do
  for seed in 1 10 42; do
    out=results/$name/$dataset/seed$seed
    [[ -f $out/results.json ]] && continue
    mkdir -p "$out"
    echo "$(date '+%F %T') $name: $dataset seed $seed"
    CUDA_VISIBLE_DEVICES=${GPU:-0} .venv/bin/python main.py --config "configs/$dataset.yaml" --seed "$seed" \
      --out "$out" ${MEM_GB:+--mem-gb "$MEM_GB"} "${overrides[@]}" > "$out/train.log" 2>&1 \
      || { echo "failed: see $out/train.log"; exit 1; }
  done
done
