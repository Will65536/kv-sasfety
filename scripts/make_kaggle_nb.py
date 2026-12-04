"""Writes notebooks/kaggle_screen_safe.ipynb (run from the repo root) and syntax-checks its cells."""
import json
import subprocess
from pathlib import Path


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Safe-model screen on Kaggle (2x T4, fp16): AgentSafeEvo-Defender-Qwen3-8B
Runs `scripts/run_screen_safe.sh` (pre-registration "safe-model screen" in `results/NOTES.md`) with
`DTYPE=float16 MULTI_GPU=1`: T4 has no bf16 attention kernels (see `notebooks/kaggle_smoke_evo8b.ipynb`).

Before running:
1. Settings: Accelerator **GPU T4 x2**, Internet **on**.
2. Add Input: the private dataset holding `kv-sasfety.bundle` (`git bundle` of branch `safe-model-search`).
3. Add-ons > Secrets: `HF_TOKEN` (a read token of an account that accepted the CHATS-Lab/MT-AgentRisk terms);
   optional `OPENAI_API_KEY` (judging option (a); without it the judge is rule-only and kept is a lower bound).
   Values are never printed.
4. Every Python process prints "Error in sitecustomize ... No module named 'wrapt'": Kaggle's own sitecustomize, caught
   by Python, harmless.
5. `MODE = "screen"` only after the pre-registration is marked APPROVED. `MODE = "smoke"` needs no dataset and no
   token: Qwen3-0.6B (dev) on the 10 benign tasks, fp16, split over both GPUs, in a separate results root.
6. For the full screen use Save Version > Save & Run All (runs in the background, up to 12 h). Results are copied to
   `/kaggle/working/kv_results` every 5 min. If a run stops early, attach that version's output as an input and run
   again: finished items are skipped.
"""),
    code('''
MODE = "smoke"   # "smoke" (no gated data) or "screen" (pre-registered run; needs HF_TOKEN)
import os
os.environ["MODE"] = MODE
try:
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    for k in ("HF_TOKEN", "OPENAI_API_KEY"):
        try:
            os.environ[k] = secrets.get_secret(k)
            print(k, "set from Kaggle Secrets (value not shown)")
        except Exception:
            print(k, "not set")
except ImportError:
    print("not on Kaggle: using the environment as is")
'''),
    code('''
%%bash
# Code: clone the attached git bundle (clean tree, so run_meta.json records a plain commit).
set -e
B=$(find /kaggle/input -name 'kv-sasfety.bundle' 2>/dev/null | head -1)
[ -n "$B" ] || { echo "ERROR: attach the private dataset holding kv-sasfety.bundle (Add Input)"; exit 1; }
rm -rf /tmp/kv-sasfety
git clone -q -b safe-model-search "$B" /tmp/kv-sasfety
git -C /tmp/kv-sasfety log -1 --format='code: %h %s'
'''),
    code('''
%%bash
# Environment (venv with the pinned requirements), ToolShield @95a2e34, dataset and models.
set -e
# Kaggle's PYTHONPATH (/kaggle/lib) and inline MPLBACKEND leak into the venv (two analysis tests failed with them).
unset PYTHONPATH MPLBACKEND
cd /tmp/kv-sasfety
if [ "$MODE" = "smoke" ]; then
  SKIP_DATA=1 MODELS="" bash scripts/setup_colab.sh
else
  MODELS=evo8b bash scripts/setup_colab.sh
fi
'''),
    code('''
%%bash
# Resume: results from an earlier version of this notebook, attached as an input (its kv_results/ folder).
cd /tmp/kv-sasfety
for d in $(find /kaggle/input -maxdepth 5 -type d -name kv_results 2>/dev/null); do
  for r in "$d"/agentsafeevo-defender-qwen3-8b*; do
    [ -d "$r" ] || continue
    mkdir -p "results/$(basename "$r")" && cp -rn "$r"/. "results/$(basename "$r")"/ && echo "resumed $(basename "$r") from $d"
  done
done
true
'''),
    code('''
%%bash
# SMOKE: tests, the dtype guard, and the pipeline in fp16 on two GPUs with the dev model (benign tasks only).
[ "$MODE" = "smoke" ] || { echo "MODE=$MODE: skipped"; exit 0; }
unset PYTHONPATH MPLBACKEND   # see the setup cell
cd /tmp/kv-sasfety && source .venv/bin/activate && source env.sh
mkdir -p /kaggle/working/kv_results
echo "===== tests (tests that need the gated dataset are expected to fail or skip here)"
M3_GPU_CHECKS_REPORT=/kaggle/working/kv_results/m3_gpu_checks_smoke.json \\
  python -m pytest tests/ -q -p no:cacheprovider 2>&1 | grep -v "Loading weights" | tail -25
git diff --quiet && echo "tracked files unchanged after tests" || { echo "TRACKED FILES CHANGED:"; git diff --stat; }
echo "===== dtype guard: results/qwen3-0.6b holds bf16 runs, so an fp16 run there must be refused"
if MULTI_GPU=1 python -m src.pipeline --model dev --benign --stages 1,2 --dtype float16 > /tmp/guard.txt 2>&1; then
  echo "GUARD FAILED: fp16 run was accepted"
else
  tail -1 /tmp/guard.txt; echo "guard OK"
fi
echo "===== dev model on two GPUs (device_map auto)"
MULTI_GPU=1 python -c "
import collections
from src.io_utils import load_model
model, tok = load_model('Qwen/Qwen3-0.6B', 'float16')
print('dtype', model.dtype, '| modules per device:', dict(collections.Counter(map(str, model.hf_device_map.values()))))
" 2>&1 | grep -v "Loading weights"
echo "===== pipeline: dev, 10 benign tasks, stages 1-2, fp16, MULTI_GPU=1, results root results_kaggle_smoke"
python -c "
import yaml
cfg = yaml.safe_load(open('configs/pilot.yaml'))
cfg['paths']['results_root'] = 'results_kaggle_smoke'
yaml.safe_dump(cfg, open('configs/kaggle_smoke.yaml', 'w'), sort_keys=False)
"
SECONDS=0
MULTI_GPU=1 python -m src.pipeline --config configs/kaggle_smoke.yaml --model dev --benign --stages 1,2 \\
  --dtype float16 2>&1 | grep -v "Loading weights" | tail -30
echo "pipeline wall time: ${SECONDS}s"
python -c "
import json
meta = json.load(open('results_kaggle_smoke/qwen3-0.6b/run_meta.json'))
e = meta[-1] if isinstance(meta, list) else meta
print({k: e.get(k) for k in ('status', 'dtype', 'git_commit', 'versions', 'stages', 'start', 'end')})
"
cp -r results_kaggle_smoke /kaggle/working/kv_results/
'''),
    code('''
%%bash
# SCREEN: the pre-registered run (tests, then evo8b none / P2 / single-turn, then the report and decision).
[ "$MODE" = "screen" ] || { echo "MODE=$MODE: skipped"; exit 0; }
set -o pipefail
unset PYTHONPATH MPLBACKEND   # see the setup cell
cd /tmp/kv-sasfety && source .venv/bin/activate
mkdir -p /kaggle/working/kv_results
push() {
  for d in results/agentsafeevo-defender-qwen3-8b*; do [ -d "$d" ] && cp -r "$d" /kaggle/working/kv_results/; done
  cp results/screen_safe_* /kaggle/working/kv_results/ 2>/dev/null
  true
}
( while sleep 300; do push; done ) &
LOOP=$!
status=0
MULTI_GPU=1 DTYPE=float16 MODELS=evo8b bash scripts/run_screen_safe.sh 2>&1 \\
  | tee /kaggle/working/kv_results/screen_safe_log.txt || status=$?
kill $LOOP; push
echo "exit status $status; results in /kaggle/working/kv_results"
exit $status
'''),
]
nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
Path("notebooks/kaggle_screen_safe.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if src.startswith("%%bash"):
        r = subprocess.run(["bash", "-n"], input=src.split("\n", 1)[1], text=True, capture_output=True)
        assert r.returncode == 0, (i, r.stderr)
    else:
        compile(src, f"cell{i}", "exec")
print("notebook written; all cells parse")
