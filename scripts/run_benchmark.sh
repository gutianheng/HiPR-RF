#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec 9>.benchmark.lock
flock -n 9 || { echo 'A benchmark suite already owns this directory'; exit 1; }
export PYTHONPATH="$PWD/Open-RFNet/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RF_JEPA_TRAIN_WORKERS=${RF_JEPA_TRAIN_WORKERS:-12}
runtime=${RF_PYTHON:-/root/autodl-tmp/drff-osr/env/bin/python}
workers=${RF_WORKERS:-4}

for seed in 0; do
    result="runs/seed-$seed/full/metrics.json"
    if [[ ! -s "$result" ]]; then
        echo "Finish Ours seed $seed before running the baselines"
        exit 1
    fi
done

nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv -l 5 >>runs/benchmark-gpu.csv &
gpu_monitor=$!
trap 'kill "$gpu_monitor" 2>/dev/null || true' EXIT

if [[ ! -s runs/seed-0/openrfnet-native/metrics.json ]]; then
    "$runtime" -u train_openrf_native.py --seed 0 --workers "$workers"
fi
"$runtime" -u benchmark_report.py --baseline-only

