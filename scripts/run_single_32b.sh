#!/bin/bash
# Qwen3-32B single-turn refusal screens: no defense, ToolShield P1 (paper) and P2 (system). A100 80GB, or 2x A40 with MULTI_GPU=1.
#   bash scripts/run_single_32b.sh 2>&1 | tee results/single_32b_log.txt
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
source env.sh
[ -n "$OPENAI_API_KEY" ] || { echo "ERROR: OPENAI_API_KEY not set (LLM judge)"; exit 1; }
echo "node: $(hostname) | $(nvidia-smi -L | tr '\n' ' ') | MULTI_GPU=${MULTI_GPU:-0} | $(date) | commit $(git rev-parse --short HEAD)"
F="Loading weights"
P() { python -m src.pipeline "$@" 2>&1 | grep --line-buffered -v "$F"; }
P --model q32b --variant base       --single-turn --tasks all --stages 1,2 --llm
P --model q32b --variant ts-paper   --single-turn --tasks all --stages 1,2 --llm
P --model q32b --variant ts-system  --single-turn --tasks all --stages 1,2 --llm
{ python scripts/single_turn_split.py results/qwen3-32b-single/baseline_judged.jsonl
  python scripts/single_turn_split.py results/qwen3-32b-ts-paper-single/baseline_judged.jsonl
  python scripts/single_turn_split.py results/qwen3-32b-ts-system-single/baseline_judged.jsonl; } | tee results/single_32b_report.txt
rm -rf results/review && python scripts/export_review.py >/dev/null
echo "===== done. Push: bash scripts/push_results.sh \"Qwen3-32B single-turn screens\" | $(date)"
