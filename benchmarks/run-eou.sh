#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$HOME/.cache/friday-eou"
export PYTHONPATH="$root/xn-ptts-0.10.2/ptts-pyo3/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ $# == 0 ]]; then set -- solo paired; fi
for mode in "$@"; do
    log="$root/$mode.log"
    if ! timeout -k 3 65 "$root/.venv/bin/python" -u eou.py "--$mode" >"$log" 2>&1; then
        tail -25 "$log"
        exit 1
    fi
done
python eou_summary.py
