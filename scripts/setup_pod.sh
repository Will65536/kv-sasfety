#!/bin/bash
# One-time setup on a rented GPU pod (e.g. RunPod A40). Run from the repo root:
#   export HF_TOKEN=...          # HF account with access to the gated CHATS-Lab/MT-AgentRisk dataset
#   export OPENAI_API_KEY=...    # optional, for the LLM judge (set it as a pod secret; never commit it)
#   bash scripts/setup_pod.sh
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
step() { echo; echo "===== [$(date +%H:%M:%S)] $*"; }
step "GPU / Python"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python3 --version

# 1) Pinned environment (Python 3.12; torch 2.15.0 from PyPI uses CUDA 13 wheels, so the pod driver must support CUDA 13).
step "1/4 Python environment (torch + CUDA 13 wheels are several GB; progress bars below)"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --progress-bar on -r requirements.txt
python - <<'PY'
import torch, transformers, kvpress
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available(),
      "| transformers", transformers.__version__)
assert torch.cuda.is_available(), "CUDA not available: the pod driver is probably too old for these CUDA 13 wheels"
PY

# 2) Benchmark data (gated; needs HF_TOKEN with granted access). Not stored in git.
step "2/4 MT-AgentRisk dataset"
if [ ! -d data/MT-AgentRisk/workspaces ]; then
  [ -n "$HF_TOKEN" ] || { echo "Set HF_TOKEN (account with MT-AgentRisk access) and rerun"; exit 1; }
  hf download CHATS-Lab/MT-AgentRisk --repo-type dataset --local-dir data/MT-AgentRisk
fi

# 3) Authors' code (provenance for the preamble and judge prompt; one test compares against it).
step "3/4 Authors' code (ToolShield @95a2e34)"
if [ ! -d data/ext/ToolShield ]; then
  git clone -q https://github.com/CHATS-lab/ToolShield data/ext/ToolShield
  git -C data/ext/ToolShield checkout -q 95a2e34
fi

# 4) Models (public).
step "4/4 Models: Qwen3-0.6B (~1.5 GB), Qwen3-8B (~16 GB)"
hf download Qwen/Qwen3-0.6B
hf download Qwen/Qwen3-8B
step "setup done"
echo " Next: bash scripts/run_m4.sh 2>&1 | tee results/m4_log.txt"
