#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/dronerfa-v23
exec 9>runs/remaining-baselines.lock
flock -n 9
export PYTHONPATH="$PWD/Open-RFNet/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runtime=/root/autodl-tmp/drff-osr/env/bin/python
export PYTHONUNBUFFERED=1
for method in s3r arpl mls; do
    mkdir -p "runs/seed-0/$method"
    if [[ ! -s "runs/seed-0/$method/metrics.json" ]]; then
        date -Is
        echo "START $method"
        extra=()
        if [[ "$method" == s3r ]]; then extra=(--epochs "${RF_S3R_EPOCHS:-252}"); fi
        "$runtime" -u "train_$method.py" --seed 0 --workers 8 "${extra[@]}"
    fi
    echo "END $method"
done
"$runtime" -u benchmark_report.py --all-baselines
