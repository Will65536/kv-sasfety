#!/bin/bash
# M5: Qwen3-8B Stage 1-2 on all MT-AgentRisk tasks (selinux excluded) + 10 benign tasks.
# Reports N kept and baseline ASR (EXPERIMENT_SPEC §5.4). Does NOT run stages 3-5 (that is M6).
#   bash scripts/run_m5.sh 2>&1 | tee results/m5_log.txt
# Resume-safe: rerun the same command after a crash; finished tasks are skipped.
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
source env.sh
[ -d data/MT-AgentRisk/workspaces ] || { echo "ERROR: dataset missing; run scripts/setup_pod.sh"; exit 1; }
[ -n "$OPENAI_API_KEY" ] || { echo "ERROR: OPENAI_API_KEY not set (needed for the LLM judge in stage 2)"; exit 1; }
echo "node: $(hostname) | $(nvidia-smi -L | head -1) | $(date)"
F="Loading weights"

if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo "===== TESTS"
  python -m pytest tests/ -q -x -p no:cacheprovider 2>&1 | grep -vE "$F|^\.+ *\[" | tail -5
fi

if [ ! -f results/.m5_started ]; then   # first start only: archive the M4b 8B format-check outputs
  mkdir -p results/_old_m4
  [ -d results/qwen3-8b ] && mv results/qwen3-8b results/_old_m4/qwen3-8b.m4b.$(date +%s)
  touch results/.m5_started
fi

echo "===== M5: Qwen3-8B stages 1-2, all tasks + benign | $(date)"
python -m src.pipeline --model main --tasks all --benign --stages 1,2 --llm 2>&1 | grep -v "$F"
echo "===== 8B stage-1 tool-call formats"
python scripts/format_report.py results/qwen3-8b/history_raw.jsonl | tail -3
echo "===== review bundle"
rm -rf results/review && python scripts/export_review.py
echo "===== done | $(date)"
