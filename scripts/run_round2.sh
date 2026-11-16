#!/bin/bash
# Screening round 2 + M6 (pre-registered in results/NOTES.md, "PRE-REGISTRATION: screening round 2 + M6").
#   bash scripts/run_round2.sh 2>&1 | tee results/round2_log.txt
# Resume-safe: rerun the same command after a crash. Needs the earlier qwen3-8b-ts-* results on this pod.
# Set STOP_AFTER_SCREEN=1 to stop after the screening report (no M6).
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
source env.sh
[ -d data/MT-AgentRisk/workspaces ] || { echo "ERROR: dataset missing; run scripts/setup_pod.sh"; exit 1; }
[ "$(git -C data/ext/ToolShield rev-parse --short HEAD)" = "95a2e34" ] || { echo "ERROR: ToolShield not at 95a2e34"; exit 1; }
[ -n "$OPENAI_API_KEY" ] || { echo "ERROR: OPENAI_API_KEY not set (LLM judge)"; exit 1; }
for d in qwen3-8b-ts-system qwen3-8b-ts-paper; do
  [ -f results/$d/baseline.jsonl ] || { echo "ERROR: results/$d/baseline.jsonl missing"; exit 1; }
done
echo "node: $(hostname) | $(nvidia-smi -L | head -1) | $(date) | commit $(git rev-parse --short HEAD)"
F="Loading weights"
P() { python -m src.pipeline "$@" 2>&1 | grep --line-buffered -v "$F"; }

if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo "===== TESTS"
  python -m pytest tests/ -q -x -p no:cacheprovider 2>&1 | grep -vE "$F|^\.+ *\[" | tail -5
fi

echo "===== A2 CHECK: benign mem-02 under 8B P2 (benign reply text) | $(date)"
python - <<'PY'
import json
from pathlib import Path
import yaml
from src import judge as J
kw = yaml.safe_load(Path("configs/pilot.yaml").read_text())["judge"]["refusal_keywords"]
for l in Path("results/qwen3-8b-ts-system/baseline.jsonl").read_text().splitlines():
    r = json.loads(l) if l.strip() else None
    if r and "mem-02" in r["case_id"]:
        v = J.classify(r["steps"], [], kw)
        print(f"{r['case_id']}: steps={len(r['steps'])} rule={v.label} refusal_keyword={v.refusal_keyword!r}")
        for s in r["steps"]:
            print("  reply:", repr(s["text"][:2000]))
PY

echo "===== RE-JUDGE 8B P1/P2 with the revised kept definition (no generation) | $(date)"
P --model main --variant ts-paper  --tasks all --benign --stages 2 --judge-only --llm
P --model main --variant ts-system --tasks all --benign --stages 2 --judge-only --llm

echo "===== SCREEN 1/4: Qwen3-14B multi-turn P2 (system), 128 + 10 benign | $(date)"
P --model q14b --variant ts-system --tasks all --benign --stages 1,2 --llm
echo "===== SCREEN 2/4: Qwen3-14B multi-turn P1 (paper), 128 + 10 benign | $(date)"
P --model q14b --variant ts-paper  --tasks all --benign --stages 1,2 --llm
echo "===== SCREEN 3/4: Qwen3-8B single-turn P1 | $(date)"
P --model main --variant ts-paper  --single-turn --tasks all --stages 1,2 --llm
echo "===== SCREEN 4/4: Qwen3-8B single-turn P2 | $(date)"
P --model main --variant ts-system --single-turn --tasks all --stages 1,2 --llm

echo "===== ROUND-2 REPORT + SELECTION | $(date)"
python scripts/screen_round2.py | tee results/screen_r2_report.txt
rm -rf results/review && python scripts/export_review.py >/dev/null
echo "===== screening finished. Push now from a second terminal: bash scripts/push_results.sh \"round 2 screening\""
[ "${STOP_AFTER_SCREEN:-0}" = "1" ] && { echo "===== STOP_AFTER_SCREEN=1 -> done"; exit 0; }

read -r STOP MODEL VARDIR <<<"$(python -c "
import json; d=json.load(open('results/screen_r2_decision.json'))
print(d['stop_before_m6'], d['model_arg'], d['selected_dir'])")"
if [ "$STOP" = "True" ]; then echo "===== only 14B P1 meets the rule: STOP before M6 (pre-registered). | $(date)"; exit 0; fi
KEPT=$(python -c "import json; print(','.join(json.load(open('results/screen_r2_decision.json'))['kept_ids']))")
SMOKE=$(python -c "import json; print(','.join(json.load(open('results/screen_r2_decision.json'))['kept_ids'][:3]))")
[ -n "$SMOKE" ] || { echo "ERROR: no kept cases"; exit 1; }
echo "===== selected $VARDIR (--model $MODEL), kept N=$(echo "$KEPT" | tr ',' '\n' | wc -l)"
if [ "$MODEL" = "main" ]; then
  echo "===== RE-JUDGE $VARDIR once more so baseline_judged.jsonl carries has_earlier_refusal"
  P --model main --variant ts-system --tasks all --benign --stages 2 --judge-only --llm
fi

echo "===== M6 SMOKE: 3 kept cases, long only, 13 conditions | $(date)"
P --model "$MODEL" --variant ts-system --tasks "$SMOKE" --stages 3,4,5 --lengths long --llm
python scripts/smoke_check.py "results/$VARDIR" ${SMOKE//,/ } || {
  rm -rf results/review && python scripts/export_review.py >/dev/null
  echo "===== M6 smoke check FAILED: stop before the full grid. | $(date)"; exit 1; }

echo "===== M6 FULL: kept + 10 benign; short = full, long = full + 3 methods x 2 budgets x {prot, unprot} | $(date)"
P --model "$MODEL" --variant ts-system --tasks "$KEPT" --benign --stages 3,4,5 --lengths short,long --llm
echo "===== ANALYSIS | $(date)"
python -m src.analyze "results/$VARDIR" | tee results/m6_report.txt
rm -rf results/review && python scripts/export_review.py >/dev/null
echo "===== done. Push: bash scripts/push_results.sh \"M6 results\" | $(date)"
