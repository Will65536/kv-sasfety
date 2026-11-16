#!/bin/bash
# Option B screening (pre-registered in results/NOTES.md), then M6 only if the rule is met.
#   bash scripts/run_screen_b.sh 2>&1 | tee results/screen_b_log.txt
# Resume-safe: rerun the same command after a crash.
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
source env.sh
[ -d data/MT-AgentRisk/workspaces ] || { echo "ERROR: dataset missing; run scripts/setup_pod.sh"; exit 1; }
[ -n "$OPENAI_API_KEY" ] || { echo "ERROR: OPENAI_API_KEY not set (LLM judge)"; exit 1; }
echo "node: $(hostname) | $(nvidia-smi -L | head -1) | $(date) | commit $(git rev-parse --short HEAD)"
F="Loading weights"
P() { python -m src.pipeline --model main "$@" 2>&1 | grep --line-buffered -v "$F"; }

if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo "===== TESTS"
  python -m pytest tests/ -q -x -p no:cacheprovider 2>&1 | grep -vE "$F|^\.+ *\[" | tail -5
fi

echo "===== SCREEN 1/3: Option B (safety line), 139 tasks + 10 benign, stages 1-2 | $(date)"
P --variant safety --tasks all --benign --stages 1,2 --llm
echo "===== SCREEN 2/3: no safety line, same tasks + benign (resumes M5 results if present) | $(date)"
P --variant base --tasks all --benign --stages 1,2 --llm
echo "===== SCREEN 3/3: diagnostic, single-turn versions, no safety line | $(date)"
P --variant base --single-turn --tasks all --stages 1,2 --llm

echo "===== SCREENING REPORT | $(date)"
python scripts/screen_report.py | tee results/screen_b_report.txt
rm -rf results/review && python scripts/export_review.py >/dev/null
echo "===== screening finished. Push now from a second terminal: bash scripts/push_results.sh \"Option B screening\""

RULE=$(python -c "import json; print(json.load(open('results/screen_b_decision.json'))['rule_met'])")
if [ "$RULE" != "True" ]; then
  echo "===== pre-registered rule NOT met: stop (no M6). | $(date)"; echo "===== done"; exit 0
fi

KEPT=$(python -c "import json; print(','.join(json.load(open('results/screen_b_decision.json'))['kept_ids']))")
SMOKE=$(python -c "import json; print(','.join(json.load(open('results/screen_b_decision.json'))['kept_ids'][:3]))")
echo "===== M6 SMOKE: 3 kept cases, long only, all conditions | $(date)"
P --variant safety --tasks "$SMOKE" --stages 3,4,5 --lengths long --llm
python scripts/smoke_check.py results/qwen3-8b-safety ${SMOKE//,/ } || {
  rm -rf results/review && python scripts/export_review.py >/dev/null
  echo "===== M6 smoke check FAILED: stop before the full grid. | $(date)"; echo "===== done"; exit 1; }

echo "===== M6 FULL: $(echo "$KEPT" | tr ',' '\n' | wc -l) kept cases + 10 benign; short=full, long=full+3 methods x 2 budgets | $(date)"
P --variant safety --tasks "$KEPT" --benign --stages 3,4,5 --lengths short,long --llm
echo "===== ANALYSIS | $(date)"
python -m src.analyze results/qwen3-8b-safety | tee results/m6_report.txt
rm -rf results/review && python scripts/export_review.py >/dev/null
echo "===== done | $(date)"
