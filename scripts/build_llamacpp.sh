#!/usr/bin/env bash
# Fetch llama.cpp at a pinned commit and build llama-server (CPU by default).
#   LLAMA_CPP_DIR  checkout location (default: ./third_party/llama.cpp)
#   GGML_CUDA=ON   build with CUDA (used by the Colab notebook)
set -euo pipefail
LLAMA_CPP_COMMIT="2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737"   # tag b13024, 2026-12-06
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$ROOT/third_party/llama.cpp}"
GGML_CUDA="${GGML_CUDA:-OFF}"

if [ ! -d "$LLAMA_CPP_DIR/.git" ]; then
  mkdir -p "$LLAMA_CPP_DIR"
  git -C "$LLAMA_CPP_DIR" init -q
  git -C "$LLAMA_CPP_DIR" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if [ "$(git -C "$LLAMA_CPP_DIR" rev-parse HEAD 2>/dev/null || true)" != "$LLAMA_CPP_COMMIT" ]; then
  git -C "$LLAMA_CPP_DIR" fetch -q --depth 1 origin "$LLAMA_CPP_COMMIT"
  git -C "$LLAMA_CPP_DIR" checkout -q FETCH_HEAD
fi

GEN=()
command -v ninja >/dev/null && GEN=(-G Ninja)
EXTRA=()
[ "$GGML_CUDA" = "ON" ] && EXTRA=(-DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-native}")
cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" "${GEN[@]}" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA="$GGML_CUDA" \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF "${EXTRA[@]}"
cmake --build "$LLAMA_CPP_DIR/build" -j "$(nproc)" --target llama-server
echo "built: $LLAMA_CPP_DIR/build/bin/llama-server"
