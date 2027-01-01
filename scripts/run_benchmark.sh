#!/usr/bin/env bash
# Run baseline + speculative configs on the frozen eval set, then write the summary.
#   RUN_ID   results/<RUN_ID> (default: cpu_<UTC timestamp>)
#   LIMIT    only the first N prompts (smoke test), default all
#   CONFIGS  config files (default: configs/baseline.json configs/spec_draft.json)
#   THREADS  CPU threads per server (default: all cores)
#   INTERLEAVE=1  alternate configs per prompt with all servers loaded (less drift on shared boxes)
#   Any extra arguments are passed to llama-server (e.g. -ngl 99 for GPU offload).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
RUN_ID="${RUN_ID:-cpu_$(date -u +%Y%m%dT%H%M%SZ)}"
CONFIGS="${CONFIGS:-configs/baseline.json configs/spec_draft.json}"
ARGS=(--configs $CONFIGS --out "results/$RUN_ID")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
[ -n "${INTERLEAVE:-}" ] && ARGS+=(--interleave)
[ -n "${THREADS:-}" ] && ARGS+=(--threads "$THREADS")
[ $# -gt 0 ] && ARGS+=(--extra-server-args "$@")
PYTHONPATH="$ROOT/src" python3 -m specbench.bench "${ARGS[@]}"
PYTHONPATH="$ROOT/src" python3 -m specbench.report "results/$RUN_ID"
