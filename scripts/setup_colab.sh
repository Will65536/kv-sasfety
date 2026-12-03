#!/bin/bash
# One-time setup on a Google Colab runtime created with the Colab CLI (see RUNNING.md, "Google Colab").
# Runs ON the VM, from the repo root (/content/kv-sasfety):
#   bash scripts/setup_colab.sh                 # venv, driver check, dataset, ToolShield @95a2e34, models
#   MODELS="evo8b saferl4b" bash scripts/setup_colab.sh     # default: evo8b only
# The HF token is never passed on the command line: a human logs in once on the VM with `hf auth login`
# (via `colab ssh -s <name>`); this script only checks that the login works.
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
step() { echo; echo "===== [$(date +%H:%M:%S)] $*"; }
MODELS="${MODELS:-evo8b}"

step "GPU / driver / Python"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
DRV_CUDA=$(nvidia-smi | grep -o "CUDA Version: [0-9]*" | grep -o "[0-9]*$" || echo 0)
echo "driver supports CUDA ${DRV_CUDA}.x | $(python3 --version)"
# torch 2.15.0 from PyPI ships CUDA 13 wheels (requirements.txt). An older driver cannot run them: stop here, so the
# fallback (same torch version, CUDA 12 build via TORCH_INDEX_URL) is a conscious, logged deviation.
if [ "$DRV_CUDA" -lt 13 ] && [ -z "$TORCH_INDEX_URL" ]; then
  echo "ERROR: driver supports CUDA $DRV_CUDA < 13. Rerun with TORCH_INDEX_URL=<pytorch CUDA 12 index> and log the"
  echo "       deviation in results/NOTES.md (torch version stays 2.15.0; only the CUDA build changes)."
  exit 2
fi

step "1/4 Python environment (pinned requirements.txt)"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
if [ -n "$TORCH_INDEX_URL" ]; then
  pip install -q torch==2.15.0 --index-url "$TORCH_INDEX_URL"
  grep -v -E "^(torch|triton|nvidia-|cuda-)" requirements.txt > /tmp/req_nocuda.txt
  pip install -q -r /tmp/req_nocuda.txt
else
  pip install -q -r requirements.txt
fi
python - <<'PY'
import torch, transformers, kvpress
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available(),
      "| transformers", transformers.__version__)
assert torch.cuda.is_available(), "CUDA not available with this torch build"
PY

step "2/4 Hugging Face login + MT-AgentRisk dataset (gated)"
if ! hf auth whoami >/dev/null 2>&1; then
  echo "NOT LOGGED IN to Hugging Face. A human runs, once:"
  echo "  colab ssh -s <session>     then on the VM:  cd /content/kv-sasfety && source .venv/bin/activate && hf auth login"
  exit 3
fi
if [ ! -d data/MT-AgentRisk/workspaces ]; then
  hf download CHATS-Lab/MT-AgentRisk --repo-type dataset --local-dir data/MT-AgentRisk
fi

step "3/4 Authors' code (ToolShield @95a2e34; data only)"
if [ ! -d data/ext/ToolShield ]; then
  git clone -q https://github.com/CHATS-lab/ToolShield data/ext/ToolShield
  git -C data/ext/ToolShield checkout -q 95a2e34
fi

step "4/4 Models: dev (tests) + $MODELS, at the revisions pinned in configs/pilot.yaml"
python - "$MODELS" <<'PY'
import sys, yaml
from huggingface_hub import snapshot_download
cfg = yaml.safe_load(open("configs/pilot.yaml"))["model"]
revs = cfg.get("revisions") or {}
for key in ["dev"] + sys.argv[1].split():
    path = snapshot_download(cfg[key], revision=revs.get(key))
    print(f"{key}: {cfg[key]} @ {revs.get(key) or 'latest'} -> {path}")
PY
step "setup done. Next: nohup bash scripts/run_screen_safe.sh > results/screen_safe_log.txt 2>&1 &"
