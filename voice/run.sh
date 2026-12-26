#!/usr/bin/env bash
set -eu
script_dir="$(cd "$(dirname "$0")" && pwd)"
root="${FRIDAY_HOME:-$HOME/.cache/friday-eou}"
export PYTHONPATH="$root/xn-ptts-0.10.2/ptts-pyo3/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ ${1:-} == --desktop ]]; then
    exec "$root/.venv/bin/python" -u "$script_dir/desktop.py"
fi
if [[ ${1:-} == --learn ]]; then
    exec "$root/.venv/bin/python" -u "$script_dir/topics.py" "${@:2}"
fi
if [[ ${1:-} == --prepare ]]; then
    exec "$root/.venv/bin/python" -u "$script_dir/study.py" "${@:2}"
fi
exec "$root/.venv/bin/python" -u "$script_dir/engine.py" "$@"
