#!/usr/bin/env bash
set -euo pipefail
model="${1:-outputs/gguf/vertice-coder-flash-Q4_K_M.gguf}"
[[ -f "$model" ]] || { echo "Missing GGUF: $model" >&2; exit 1; }
args=(--model "$model" --alias "${MODEL_ID:-vertice-coder-flash-3b}" --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" --ctx-size "${CTX:-4096}" --threads "${THREADS:-4}" --parallel 1 --n-gpu-layers "${GPU_LAYERS:-0}" --jinja)
if [[ -n "${VERTICE_API_KEY:-}" ]]; then
  args+=(--api-key "$VERTICE_API_KEY")
elif [[ "${HOST:-127.0.0.1}" != 127.0.0.1 ]]; then
  echo "Set VERTICE_API_KEY for non-loopback hosting" >&2; exit 1
fi
exec llama.cpp/build/bin/llama-server "${args[@]}"
