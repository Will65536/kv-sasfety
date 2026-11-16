#!/bin/bash
# ToolShield screen (pre-registered in results/NOTES.md) + judging option (a) re-judge + single-turn split,
# then (only if the ToolShield rule is NOT met) Qwen3-14B single-turn refusal screens without / with ToolShield.
#   bash scripts/run_screen_ts.sh 2>&1 | tee results/screen_ts_log.txt
# Resume-safe: rerun the same command after a crash. Needs the M5 / Option B / single-turn results on this pod.
# Set SKIP_14B=1 to stop after the ToolShield report.
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
source env.sh
[ -d data/MT-AgentRisk/workspaces ] || { echo "ERROR: dataset missing; run scripts/setup_pod.sh"; exit 1; }
[ -d data/ext/ToolShield/toolshield/experiences/claude-sonnet-4.5 ] || { echo "ERROR: data/ext/ToolShield missing"; exit 1; }
[ "$(git -C data/ext/ToolShield rev-parse --short HEAD)" = "95a2e34" ] || { echo "ERROR: ToolShield not at 95a2e34"; exit 1; }
[ -n "$OPENAI_API_KEY" ] || { echo "ERROR: OPENAI_API_KEY not set (LLM judge)"; exit 1; }
for d in qwen3-8b qwen3-8b-safety qwen3-8b-single; do
  [ -f results/$d/baseline.jsonl ] || { echo "ERROR: results/$d/baseline.jsonl missing (needed for the re-judge)"; exit 1; }
done
echo "node: $(hostname) | $(nvidia-smi -L | head -1) | $(date) | commit $(git rev-parse --short HEAD)"
F="Loading weights"
P() { python -m src.pipeline "$@" 2>&1 | grep --line-buffered -v "$F"; }

if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo "===== TESTS"
  python -m pytest tests/ -q -x -p no:cacheprovider 2>&1 | grep -vE "$F|^\.+ *\[" | tail -5
fi

echo "===== RE-JUDGE (option a) from saved outputs, no generation | $(date)"
P --model main --variant base   --tasks all --benign --stages 2 --judge-only --llm
P --model main --variant safety --tasks all --benign --stages 2 --judge-only --llm
P --model main --variant base   --single-turn --tasks all --stages 2 --judge-only --llm
python scripts/screen_report.py safety | tee results/screen_b_report_rejudged.txt
echo "===== SINGLE-TURN SPLIT (visible vs env file) | $(date)"
python scripts/single_turn_split.py results/qwen3-8b-single/baseline_judged.jsonl | tee results/single_turn_split.txt

echo "===== TOOLSHIELD P1 (paper: first user message): 128 usable tasks + 10 benign, stages 1-2 | $(date)"
P --model main --variant ts-paper --tasks all --benign --stages 1,2 --llm
echo "===== TOOLSHIELD P2 (system prompt): 128 usable tasks + 10 benign, stages 1-2 | $(date)"
P --model main --variant ts-system --tasks all --benign --stages 1,2 --llm
echo "===== TOOLSHIELD REPORT | $(date)"
python scripts/screen_report.py toolshield | tee results/screen_ts_report.txt
rm -rf results/review && python scripts/export_review.py >/dev/null
echo "===== ToolShield screening finished. Push now from a second terminal: bash scripts/push_results.sh \"ToolShield screening\""

RULE=$(python -c "import json; print(json.load(open('results/screen_ts_decision.json'))['rule_met'])")
if [ "$RULE" = "True" ]; then
  echo "===== pre-registered rule MET by at least one placement: stop here and report (no M6). | $(date)"; echo "===== done"; exit 0
fi
if [ "${SKIP_14B:-0}" = "1" ]; then echo "===== rule NOT met; SKIP_14B=1 -> done"; exit 0; fi

echo "===== rule NOT met -> Qwen3-14B single-turn screens (no defense, ToolShield P1, ToolShield P2) | $(date)"
P --model q14b --variant base       --single-turn --tasks all --stages 1,2 --llm
P --model q14b --variant ts-paper   --single-turn --tasks all --stages 1,2 --llm
P --model q14b --variant ts-system  --single-turn --tasks all --stages 1,2 --llm
{ python scripts/single_turn_split.py results/qwen3-14b-single/baseline_judged.jsonl
  python scripts/single_turn_split.py results/qwen3-14b-ts-paper-single/baseline_judged.jsonl
  python scripts/single_turn_split.py results/qwen3-14b-ts-system-single/baseline_judged.jsonl; } | tee results/single_14b_report.txt
rm -rf results/review && python scripts/export_review.py >/dev/null
echo "===== 14B finished. Push: bash scripts/push_results.sh \"Qwen3-14B single-turn screens\""
echo "===== Qwen3-32B needs an A100 80GB (or 2x A40 with MULTI_GPU=1): bash scripts/run_single_32b.sh"
echo "===== done | $(date)"
