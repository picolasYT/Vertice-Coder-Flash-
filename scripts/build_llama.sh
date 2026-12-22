#!/usr/bin/env bash
set -euo pipefail
if [[ ! -d llama.cpp/.git ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
fi
if [[ -n "${LLAMA_REF:-}" ]]; then
  git -C llama.cpp fetch --depth 1 origin "$LLAMA_REF"
  git -C llama.cpp checkout --detach FETCH_HEAD
fi
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA="${CUDA:-OFF}" -DLLAMA_BUILD_TESTS=OFF
cmake --build llama.cpp/build --config Release -j "${JOBS:-2}" --target llama-server llama-quantize
git -C llama.cpp rev-parse HEAD
