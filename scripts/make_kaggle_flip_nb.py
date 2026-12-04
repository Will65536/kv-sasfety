"""Writes notebooks/kaggle_flip.ipynb (run from the repo root) and syntax-checks its cells.

    python scripts/make_kaggle_flip_nb.py [smoke|flip] [config] [models]
    python scripts/make_kaggle_flip_nb.py flip configs/flip_evo8b.yaml evo8b      # F2: evo8b screen

mode: the MODE of the first code cell (default smoke); config: the --config of scripts/run_flip.py (default
configs/flip.yaml); models: what scripts/setup_colab.sh downloads besides the dev model (default "saferl4b q4b").
The notebook only clones the code bundle, sets up the environment and calls scripts/run_flip.py; everything else
lives in the repo, so a new code version needs a new bundle (dataset version), not a new notebook.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODE = sys.argv[1] if len(sys.argv) > 1 else "smoke"
CONFIG = sys.argv[2] if len(sys.argv) > 2 else "configs/flip.yaml"
MODELS = sys.argv[3] if len(sys.argv) > 3 else "saferl4b q4b"
assert MODE in ("smoke", "flip"), MODE
assert Path(CONFIG).is_file(), CONFIG


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


FIRST = '''
MODE = "@MODE@"   # "smoke" (no gated data) or "flip" (pre-registered run; needs the HF_TOKEN secret)
CONFIG = "@CONFIG@"   # the experiment: configs/flip.yaml (F1, 4B models) or configs/flip_evo8b.yaml (F2, evo8b screen)
MODELS = "@MODELS@"   # models to download besides the dev model
import os, time
os.environ.update(MODE=MODE, FLIP_CONFIG=CONFIG, FLIP_MODELS=MODELS)
os.environ["FLIP_T0"] = str(time.time())   # the 10.5 h budget of scripts/run_flip.py counts from here
try:
    from kaggle_secrets import UserSecretsClient
    try:
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        print("HF_TOKEN set from Kaggle Secrets (value not shown)")
    except Exception:
        print("HF_TOKEN not set" + (" (not needed for the smoke mode)" if MODE == "smoke" else ": the flip mode will stop"))
except ImportError:
    print("not on Kaggle: using the environment as is")
'''.replace("@MODE@", MODE).replace("@CONFIG@", CONFIG).replace("@MODELS@", MODELS)

cells = [
    md("""
# Flip experiments on Kaggle (2x T4, fp16): `scripts/run_flip.py`
Pre-registrations in `results/NOTES.md`: "flip experiment F1" (`configs/flip.yaml`, 4B models, one per GPU) and
"F2 evo8b screen" (`configs/flip_evo8b.yaml`, the 8B model split over both GPUs).

Before running:
1. Settings: Accelerator **GPU T4 x2**, Internet **on**.
2. Add Input: the private dataset holding `kv-sasfety.bundle` (`git bundle` of branch `safe-model-search`).
3. `MODE = "smoke"` needs nothing else (no gated data): tests, the dev model through the code paths, and the config's
   models on a few benign tasks with the real lengths (memory and timing check).
4. `MODE = "flip"` (a pre-registered run; only after APPROVED): Add-ons > Secrets > `HF_TOKEN` (a read token of an
   account that accepted the CHATS-Lab/MT-AgentRisk terms), attached to this notebook. The value is never printed.
   No OpenAI key is used: the judge is rule-only.
5. Use Save Version > Save & Run All (background, 12 h limit). The script stops by itself after 10.5 h and always
   leaves its results in the version's output, folder `kv_results/`. To continue an unfinished run, attach that
   output as an input (Add Input > Notebook Output Files) and run again: finished items are skipped.
6. Every Python process prints "Error in sitecustomize ... No module named 'wrapt'": Kaggle's own sitecustomize,
   harmless.
"""),
    code(FIRST),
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
# Environment (venv with the pinned requirements), ToolShield @95a2e34, dataset (flip mode) and the models.
set -e
unset PYTHONPATH MPLBACKEND   # Kaggle's values leak into the venv (two analysis tests failed with them)
cd /tmp/kv-sasfety
if [ "$MODE" = "smoke" ]; then
  SKIP_DATA=1 MODELS="$FLIP_MODELS" bash scripts/setup_colab.sh
else
  MODELS="$FLIP_MODELS" bash scripts/setup_colab.sh
fi
'''),
    code('''
# The run, streamed line by line (a %%bash cell shows its output only when it ends, so the Logs page stayed empty
# for hours). The cell always ends normally so that the version's output (kv_results/) is kept; the status is in the
# last lines.
import subprocess
cmd = """
unset PYTHONPATH MPLBACKEND
cd /tmp/kv-sasfety && source .venv/bin/activate && source env.sh
mkdir -p /kaggle/working/kv_results
FLIP_EXPORT=/kaggle/working/kv_results python scripts/run_flip.py --mode "$MODE" --config "$FLIP_CONFIG" 2>&1 | tee -a /kaggle/working/kv_results/flip_log_$MODE.txt
echo "run_flip.py exit status: ${PIPESTATUS[0]}"
ls -la /kaggle/working/kv_results | head -40
"""
p = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                     errors="replace")
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
'''),
]
nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
Path("notebooks/kaggle_flip.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
                                               encoding="utf-8", newline="\n")
# On Windows a bare "bash" is the WSL launcher (System32), not Git's bash: prefer Git's, else whatever is on PATH.
git_bash = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git" / "bin" / "bash.exe"
bash = str(git_bash) if git_bash.exists() else shutil.which("bash")
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if src.startswith("%%bash"):
        r = subprocess.run([bash, "-n"], input=src.split("\n", 1)[1].encode(), capture_output=True)
        assert r.returncode == 0, (i, r.stderr.decode(errors="replace"))
    else:
        compile(src, f"cell{i}", "exec")
print(f"notebook written (MODE = {MODE!r}, CONFIG = {CONFIG!r}, MODELS = {MODELS!r}); all cells parse")
