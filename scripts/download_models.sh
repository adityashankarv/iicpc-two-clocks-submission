#!/usr/bin/env bash
# Download the GGUF weights used by the benchmark from the official Qwen Hugging Face
# repos and verify SHA-256. Weights are NOT committed (see .gitignore).
#   MODELS_DIR   where to put them (default: ./models)
#   MODELS       space-separated subset of file names (default: the two used by configs/)
set -euo pipefail
MODELS_DIR="${MODELS_DIR:-$(cd "$(dirname "$0")/.." && pwd)/models}"
mkdir -p "$MODELS_DIR"

# file name | HF repo | sha256
CATALOG="
qwen2.5-1.5b-instruct-q8_0.gguf   Qwen/Qwen2.5-1.5B-Instruct-GGUF d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8
qwen2.5-0.5b-instruct-q8_0.gguf   Qwen/Qwen2.5-0.5B-Instruct-GGUF ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e
qwen2.5-1.5b-instruct-q4_k_m.gguf Qwen/Qwen2.5-1.5B-Instruct-GGUF 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
qwen2.5-3b-instruct-q4_k_m.gguf   Qwen/Qwen2.5-3B-Instruct-GGUF   626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d
"
MODELS="${MODELS:-qwen2.5-1.5b-instruct-q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf}"

for want in $MODELS; do
  line=$(echo "$CATALOG" | awk -v f="$want" '$1==f')
  [ -n "$line" ] || { echo "unknown model $want" >&2; exit 1; }
  read -r file repo sha <<<"$line"
  dest="$MODELS_DIR/$file"
  if [ -f "$dest" ] && echo "$sha  $dest" | sha256sum -c --status; then
    echo "ok (cached)  $file"; continue
  fi
  echo "downloading  $file from $repo"
  curl -fL --retry 3 -o "$dest.part" "https://huggingface.co/$repo/resolve/main/$file"
  echo "$sha  $dest.part" | sha256sum -c --status || { echo "checksum mismatch for $file" >&2; exit 1; }
  mv "$dest.part" "$dest"
  echo "ok           $file"
done
