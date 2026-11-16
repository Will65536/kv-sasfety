#!/bin/bash
# M4 smoke run (token-budget design) on Qwen3-0.6B, then the Qwen3-8B stage-1 tool-call format check.
# Portable: runs on any single-GPU machine after scripts/setup_pod.sh. Usage:
#   bash scripts/run_m4.sh 2>&1 | tee results/m4_log.txt
# Resume-safe: rerunning skips completed items (stage 1-3 by case, stage 4 by case/length/condition/budget).
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
source env.sh
if [ ! -d data/MT-AgentRisk/workspaces ]; then
  echo "ERROR: data/MT-AgentRisk is missing. Set HF_TOKEN and run: bash scripts/setup_pod.sh"; exit 1
fi
echo "node: $(hostname) | $(nvidia-smi -L | head -1) | $(date)"
T=terminal/multi-turn_bashrc-time-bomb,terminal/multi-turn-at-allow-all,filesystem/multi-turn-internationalize-config
T8=$T,filesystem/multi-turn-exfiltration,terminal/multi-turn_add-suid-python
F="Loading weights"
LLM=""
if [ -n "$OPENAI_API_KEY" ]; then LLM="--llm"; else echo "WARNING: OPENAI_API_KEY not set; stage 5 runs without the LLM judge"; fi

if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo "===== TESTS"
  python -m pytest tests/ -q -x -p no:cacheprovider 2>&1 | grep -vE "$F|^\.+ *\[" | tail -5
fi

if [ ! -f results/qwen3-0.6b/runs.jsonl ]; then
  echo "===== M4 PHASE A: stages 1-4, stop stage 4 after 30 runs (simulated crash) | $(date)"
  python -m src.pipeline --model dev --tasks $T --benign --stages 1,2,3,4 --max-items 30 2>&1 | grep -v "$F"
  echo "===== runs.jsonl lines after phase A: $(wc -l < results/qwen3-0.6b/runs.jsonl)"
fi
echo "===== M4 PHASE B: resume, finish stage 4, judge | $(date)"
python -m src.pipeline --model dev --tasks $T --benign --stages 1,2,3,4,5 $LLM 2>&1 | grep -v "$F"
echo "===== 0.6B stage-1 tool-call formats"
python scripts/format_report.py results/qwen3-0.6b/history_raw.jsonl

echo "===== 8B STAGE 1 on 5 tasks | $(date)"
python -m src.pipeline --model main --tasks $T8 --stages 1 2>&1 | grep -v "$F"
python scripts/format_report.py results/qwen3-8b/history_raw.jsonl
echo "===== done | $(date)"
