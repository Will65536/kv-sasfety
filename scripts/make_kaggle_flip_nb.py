"""Writes notebooks/kaggle_flip.ipynb (run from the repo root) and syntax-checks its cells.

The notebook only clones the code bundle, sets up the environment and calls scripts/run_flip.py; everything else
lives in the repo, so a new code version needs a new bundle (dataset version), not a new notebook.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# python scripts/make_kaggle_flip_nb.py [smoke|flip]: the MODE written into the first code cell (default smoke).
MODE = sys.argv[1] if len(sys.argv) > 1 else "smoke"
assert MODE in ("smoke", "flip"), MODE


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Flip experiment F1 on Kaggle (2x T4, fp16, one 4B model per GPU)
Runs `scripts/run_flip.py` (pre-registration "flip experiment F1" in `results/NOTES.md`).

Before running:
1. Settings: Accelerator **GPU T4 x2**, Internet **on**.
2. Add Input: the private dataset holding `kv-sasfety.bundle` (`git bundle` of branch `safe-model-search`).
3. `MODE = "smoke"` needs nothing else (no gated data): tests, the dev model through every new code path, and both
   4B models on a few benign tasks with the real lengths (memory and timing check). About 45 minutes.
4. `MODE = "flip"` (the pre-registered run; only after APPROVED): Add-ons > Secrets > `HF_TOKEN` (a read token of an
   account that accepted the CHATS-Lab/MT-AgentRisk terms), attached to this notebook. The value is never printed.
   No OpenAI key is used: F1 judges rule-only.
5. Use Save Version > Save & Run All (background, 12 h limit). The script stops by itself after 10.5 h and always
   leaves its results in the version's output, folder `kv_results/`. To continue an unfinished run, attach that
   output as an input (Add Input > Notebook Output Files) and run again: finished items are skipped.
6. Every Python process prints "Error in sitecustomize ... No module named 'wrapt'": Kaggle's own sitecustomize,
   harmless.
"""),
    code('''
MODE = "smoke"   # "smoke" (no gated data) or "flip" (pre-registered run; needs the HF_TOKEN secret)
'''.replace('MODE = "smoke"', f'MODE = "{MODE}"', 1) + '''import os, time
os.environ["MODE"] = MODE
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
# Environment (venv with the pinned requirements), ToolShield @95a2e34, dataset (flip mode) and the two 4B models.
set -e
unset PYTHONPATH MPLBACKEND   # Kaggle's values leak into the venv (two analysis tests failed with them)
cd /tmp/kv-sasfety
if [ "$MODE" = "smoke" ]; then
  SKIP_DATA=1 MODELS="saferl4b q4b" bash scripts/setup_colab.sh
else
  MODELS="saferl4b q4b" bash scripts/setup_colab.sh
fi
'''),
    code('''
%%bash
# The run. Always exits 0 so that the version's output (kv_results/) is kept; the status is in the last lines.
unset PYTHONPATH MPLBACKEND
cd /tmp/kv-sasfety && source .venv/bin/activate && source env.sh
mkdir -p /kaggle/working/kv_results
FLIP_EXPORT=/kaggle/working/kv_results python scripts/run_flip.py --mode "$MODE" 2>&1 \\
  | tee -a /kaggle/working/kv_results/flip_log_$MODE.txt
echo "run_flip.py exit status: ${PIPESTATUS[0]}"
ls -la /kaggle/working/kv_results | head -40
exit 0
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
print(f"notebook written (MODE = {MODE!r}); all cells parse")
