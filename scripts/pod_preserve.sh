#!/bin/bash
# Before STOPPING a RunPod pod (only /workspace survives a stop). Run from the repo root on the pod:
#   bash scripts/pod_preserve.sh            # report only: processes, git state, what lives outside /workspace, sizes
#   MOVE=1 bash scripts/pod_preserve.sh     # also move the HF model cache and the deploy key into /workspace
# Never prints secret values (only whether files/vars exist).
set -o pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
h() { echo; echo "===== $*"; }

h "1. RUNNING JOBS"
tmux ls 2>/dev/null || echo "no tmux sessions"
ps -eo pid,etime,cmd | grep -E "python|pytest|src\.pipeline|run_[a-z0-9]+\.sh" | grep -v grep | cut -c1-150 \
  || echo "no python/pipeline processes"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/GPU process: /'
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && echo "GPU: no compute processes"

h "2. GIT STATE (branch pilot)"
git fetch -q origin pilot 2>/dev/null
git status --short --branch | head -20
echo "local commits not on origin/pilot: $(git rev-list --count origin/pilot..HEAD 2>/dev/null || echo ?)"
echo "uncommitted tracked changes: $(git diff --name-only HEAD | wc -l)"

h "3. RESULTS KEPT ONLY ON THIS POD (gitignored; survive under /workspace)"
find results -name "*.jsonl" -printf "%8k KB  %p\n" | sort -k3 | head -80
echo "total jsonl: $(find results -name '*.jsonl' | wc -l) files, $(du -ch $(find results -name '*.jsonl') 2>/dev/null | tail -1 | cut -f1)"

h "4. OUTSIDE /workspace (wiped on stop)"
echo "HOME=$HOME  (repo at $REPO)"
case "$REPO" in /workspace/*) echo "repo is under /workspace: OK";; *) echo "WARNING: repo is NOT under /workspace";; esac
VENV_PY="$(readlink -f .venv/bin/python 2>/dev/null)"
echo "venv: $REPO/.venv ($(du -sh .venv 2>/dev/null | cut -f1)); its python -> $VENV_PY (base image, restored on start)"
HFC="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
echo "HF hub cache in use: $HFC"
for d in "$HOME/.cache/huggingface/hub" /workspace/hf_cache/hub; do
  [ -d "$d" ] && { echo "  $d: $(du -sh "$d" | cut -f1)"; ls "$d" | grep '^models--' | sed 's/^/    /'; }
done
[ -f "$HOME/.cache/huggingface/token" ] && echo "HF token file: $HOME/.cache/huggingface/token (wiped; HF_TOKEN env/pod secret needed again)"
for f in "$HOME/.ssh/pod_key" "$HOME/.openai_key"; do [ -e "$f" ] && echo "secret file present (wiped on stop): $f"; done
for v in HF_TOKEN OPENAI_API_KEY; do [ -n "${!v}" ] && echo "env var $v is set (pod env/secret? check the pod template)"; done
du -sh "$HOME" 2>/dev/null | sed 's/^/home total: /'

if [ "${MOVE:-0}" = "1" ]; then
  h "MOVE=1: moving expensive items into /workspace"
  if [ -d "$HOME/.cache/huggingface/hub" ] && [ ! -L "$HOME/.cache/huggingface/hub" ]; then
    mkdir -p /workspace/hf_cache
    if [ -d /workspace/hf_cache/hub ]; then
      rsync -a "$HOME/.cache/huggingface/hub/" /workspace/hf_cache/hub/ && rm -rf "$HOME/.cache/huggingface/hub"
    else
      mv "$HOME/.cache/huggingface/hub" /workspace/hf_cache/hub
    fi
    echo "HF cache now at /workspace/hf_cache/hub ($(du -sh /workspace/hf_cache/hub | cut -f1)); env.sh uses it automatically"
  fi
  if [ -f "$HOME/.ssh/pod_key" ]; then
    mkdir -p /workspace/.keys && chmod 700 /workspace/.keys
    cp "$HOME/.ssh/pod_key" /workspace/.keys/pod_key && chmod 600 /workspace/.keys/pod_key
    [ -f "$HOME/.ssh/pod_key.pub" ] && cp "$HOME/.ssh/pod_key.pub" /workspace/.keys/
    echo "deploy key copied to /workspace/.keys/ (restore: see NEXT_SESSION.md)"
  fi
fi

h "5. SIZES"
du -sh /workspace 2>/dev/null
du -sh /workspace/* /workspace/.[!.]* 2>/dev/null | sort -h | tail -10
df -h /workspace | tail -1
