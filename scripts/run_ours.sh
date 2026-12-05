#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec 9>.ours-suite.lock
flock -n 9 || { echo 'An Ours suite already owns this directory'; exit 1; }
export PYTHONPATH="$PWD/Open-RFNet/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export RF_JEPA_TRAIN_WORKERS=${RF_JEPA_TRAIN_WORKERS:-12}
runtime=${RF_PYTHON:-/root/autodl-tmp/drff-osr/env/bin/python}
workers=${RF_WORKERS:-4}
"$runtime" -u preflight_data.py
"$runtime" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA with BF16 is required"'
mkdir -p runs
if [[ -s spectrum-scaling-seed-0.json && ! -s spectrum-audit-seed-0.json ]] &&
   ! tmux has-session -t dronerfa-spectrum-cpu 2>/dev/null; then
    tmux new-session -d -s dronerfa-spectrum-cpu -c "$PWD" \
        "export PYTHONPATH='$PWD/Open-RFNet/src' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; exec nice -n 15 ionice -c 3 '$runtime' -u prepare_spectra_cpu.py >>spectrum-cpu.log 2>&1"
fi
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv -l 5 >>runs/ours-gpu.csv &
gpu_monitor=$!
trap 'kill "$gpu_monitor" 2>/dev/null || true' EXIT
for seed in 0; do
    result="runs/seed-$seed/full/metrics.json"
    if [[ -s "$result" ]]; then
        "$runtime" -c 'import json, sys; from ours import PROTOCOL; assert json.load(open(sys.argv[1]))["protocol"] == PROTOCOL' "$result"
        continue
    fi
    if [[ ! -s "spectrum-scaling-seed-$seed.json" && ! -s "spectrum-audit-seed-$seed.json" ]]; then
        "$runtime" -u spectrum_audit.py --seed "$seed" --workers "$workers"
    fi
    if [[ "$seed" == 0 && ! -s gpu-preflight.json ]]; then
        "$runtime" -u preflight_gpu.py --workers "$workers"
    fi
    "$runtime" -u train_ours.py --seed "$seed" --workers "$workers"
    "$runtime" -u final_eval.py --seed "$seed" --workers "$workers"
done
