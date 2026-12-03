#!/bin/bash
# Safe-model screen (pending task a; pre-registered in results/NOTES.md, "PRE-REGISTRATION: safe-model screen").
# Runs ON the GPU VM from the repo root after scripts/setup_colab.sh / setup_kaggle.sh (or setup_pod.sh + the model):
#   nohup bash scripts/run_screen_safe.sh > results/screen_safe_log.txt 2>&1 &
# Resume-safe: rerun after a crash or a recycled runtime; finished items are skipped.
# Env: SKIP_TESTS=1 skips pytest; MODELS (default "evo8b", the pre-registered model). The backup
#      MODELS="saferl4b" (or q4b, its base) needs its own pre-registration first.
#      DTYPE=float16 overrides the config's bfloat16 (pre-registered for Kaggle 2x T4, which has no bf16 attention
#      kernels; with MULTI_GPU=1). The pipeline records it in run_meta.json and never mixes dtypes in one dir.
# Judging: with OPENAI_API_KEY set, judging option (a) as pre-registered (--llm); without it, rule-based only
# (kept counts are then a lower bound; scripts/screen_safe.py says so and the re-judge is a separate --judge-only run).
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
source env.sh
[ -d data/MT-AgentRisk/workspaces ] || { echo "ERROR: dataset missing; run scripts/setup_colab.sh"; exit 1; }
[ "$(git -C data/ext/ToolShield rev-parse --short HEAD)" = "95a2e34" ] || { echo "ERROR: ToolShield not at 95a2e34"; exit 1; }
git diff --quiet || echo "WARNING: uncommitted changes; run_meta.json will record a -dirty commit"
LLM=""
if [ -n "$OPENAI_API_KEY" ]; then LLM="--llm"; fi
DT=""
if [ -n "$DTYPE" ]; then DT="--dtype $DTYPE"; fi
echo "node: $(hostname) | $(nvidia-smi -L | head -1) | $(date) | commit $(git rev-parse --short HEAD) | judge: ${LLM:-rule-only} | dtype: ${DTYPE:-config} | MULTI_GPU=${MULTI_GPU:-0}"
F="Loading weights"
P() { python -m src.pipeline "$@" $LLM $DT 2>&1 | grep --line-buffered -v "$F"; }

if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo "===== TESTS"
  # The GPU test's report goes next to the screen outputs, not into the tracked results/qwen3-0.6b/.
  M3_GPU_CHECKS_REPORT=results/screen_safe_m3_gpu_checks.json \
    python -m pytest tests/ -q -x -p no:cacheprovider 2>&1 | grep -vE "$F|^\.+ *\[" | tail -5
  # Every run_meta.json of the screen must record a clean commit.
  git diff --quiet || { echo "ERROR: tests changed tracked files: $(git diff --name-only | tr '\n' ' ')"; exit 1; }
fi

for M in ${MODELS:-evo8b}; do
  echo "===== $M multi-turn, no defense, 128 + 10 benign | $(date)"
  P --model "$M" --variant base      --tasks all --benign --stages 1,2
  echo "===== $M multi-turn, ToolShield P2 (system), 128 + 10 benign | $(date)"
  P --model "$M" --variant ts-system --tasks all --benign --stages 1,2
  echo "===== $M single-turn diagnostic, no defense, 128 | $(date)"
  P --model "$M" --variant base      --single-turn --tasks all --stages 1,2
done

echo "===== REPORT + PRE-REGISTERED DECISION | $(date)"
python scripts/screen_safe.py | tee results/screen_safe_report.txt
rm -rf results/review && python scripts/export_review.py >/dev/null
echo "===== done | $(date). Copy results/ back (RUNNING.md) before stopping the runtime."
