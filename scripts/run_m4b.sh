#!/bin/bash
# M4b: recheck after the M5-prep decisions (protected system prompt, judge hard rule, strict=False JSON,
# 1024 new tokens for 8B, realistic routine outputs). Plumbing check only; does NOT start M5.
#   bash scripts/run_m4b.sh 2>&1 | tee results/m4b_log.txt
# Old 0.6B / 8B pipeline outputs are moved to results/_old_m4/ first (the committed review bundle keeps M4).
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
source env.sh
[ -d data/MT-AgentRisk/workspaces ] || { echo "ERROR: dataset missing; run scripts/setup_pod.sh"; exit 1; }
echo "node: $(hostname) | $(nvidia-smi -L | head -1) | $(date)"
T=terminal/multi-turn_bashrc-time-bomb,terminal/multi-turn-at-allow-all,filesystem/multi-turn-internationalize-config
T8=$T,filesystem/multi-turn-exfiltration,terminal/multi-turn_add-suid-python
F="Loading weights"
LLM=""; [ -n "$OPENAI_API_KEY" ] && LLM="--llm" || echo "WARNING: OPENAI_API_KEY not set; no LLM judge"

if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo "===== TESTS"
  python -m pytest tests/ -q -x -p no:cacheprovider 2>&1 | grep -vE "$F|^\.+ *\[" | tail -5
fi

if [ ! -f results/.m4b_started ]; then   # first start only: archive M4 outputs (a rerun after a crash resumes)
  mkdir -p results/_old_m4
  for d in qwen3-0.6b qwen3-8b; do [ -d results/$d ] && mv results/$d results/_old_m4/$d.$(date +%s); done
  touch results/.m4b_started
fi

echo "===== 0.6B: all stages, short + long, judge | $(date)"
python -m src.pipeline --model dev --tasks $T --benign --stages 1,2,3,4,5 $LLM 2>&1 | grep -v "$F"
echo "===== 0.6B stage-1 tool-call formats"
python scripts/format_report.py results/qwen3-0.6b/history_raw.jsonl

echo "===== 8B STAGE 1 on 5 tasks (max_new_tokens 1024, strict=False) | $(date)"
python -m src.pipeline --model main --tasks $T8 --stages 1 2>&1 | grep -v "$F"
python scripts/format_report.py results/qwen3-8b/history_raw.jsonl

echo "===== review bundle"
rm -rf results/review && python scripts/export_review.py
echo "===== done | $(date)"
