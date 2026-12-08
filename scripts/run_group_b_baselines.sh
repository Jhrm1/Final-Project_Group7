#!/usr/bin/env bash
# Issue #7: run the matched BiLSTM and BiGRU baselines on one CUDA host.
set -euo pipefail

allow_cpu=0
if [[ ${1:-} == --allow-cpu ]]; then
    allow_cpu=1
    shift
fi
if [[ $# != 1 ]]; then
    printf 'Usage: bash %s [--allow-cpu] OUTPUT_DIRECTORY\n' "$0" >&2
if [[ $# != 1 ]]; then
    printf 'Usage: bash %s OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi

project_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$project_dir"
output_root=$1
python_bin=${GROUP_B_PYTHON:-python3}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}

mkdir -p -- "$output_root"
for model in lstm gru; do
    if [[ -e "$output_root/$model" || -e "$output_root/$model.log" ]]; then
        printf 'Run already exists for %s under %s. Choose a fresh output directory.\n' \
            "$model" "$output_root" >&2
        exit 2
    fi
done

trap 'status=$?; printf "[%s] Issue #7 runner exit status: %d\n" "$(date -u +%FT%TZ)" "$status"' EXIT
run_args=(--hidden-dim 128 --num-layers 1 --dropout 0.3 --seed 42 --epochs 25)
if [[ $allow_cpu == 0 ]]; then
    run_args+=(--require-cuda)
else
    printf 'CPU fallback was explicitly allowed; recorded provenance identifies the actual device.\n'
fi
run_args=(--hidden-dim 128 --num-layers 1 --dropout 0.3 --seed 42 --epochs 25 --require-cuda)
for model in lstm gru; do
    printf '[%s] Starting %s baseline\n' "$(date -u +%FT%TZ)" "$model"
    "$python_bin" -u scripts/03_rnn_lstm_gru.py train \
        --model "$model" "${run_args[@]}" --output-dir "$output_root/$model" \
        2>&1 | tee "$output_root/$model.log"
    printf '[%s] Completed %s baseline\n' "$(date -u +%FT%TZ)" "$model"
done
