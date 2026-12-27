#!/usr/bin/env bash
set -euo pipefail
root="${FRIDAY_HOME:-$HOME/.cache/friday-eou}"
model=sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
uv pip install --python "$root/.venv/bin/python" sherpa-onnx==2.0.4
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
curl -fLsS "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/$model.tar.bz2" -o "$archive"
printf 'f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a  %s\n' "$archive" | sha256sum -c -
tar -xjf "$archive" -C "$root" "$model"
