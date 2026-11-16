# Source before any run:  source env.sh
# Works on Delta and on a rented pod (RunPod etc.): paths are derived from this file's location.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$REPO/.venv/bin/activate" ]; then source "$REPO/.venv/bin/activate"; fi
# HF cache: keep an existing setting; on Delta use the project cache (keeps ~/.cache/huggingface/token usable).
# On a pod, a cache under /workspace survives a pod stop (scripts/pod_preserve.sh moves it there).
if [ -z "$HF_HUB_CACHE" ] && [ -d /workspace/hf_cache/hub ]; then
  export HF_HUB_CACHE=/workspace/hf_cache/hub
fi
if [ -z "$HF_HUB_CACHE" ] && [ -d /work/nvme/bgxm/wliu12/hf_cache/hub ]; then
  export HF_HUB_CACHE=/work/nvme/bgxm/wliu12/hf_cache/hub
fi
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1   # progress lines appear immediately when piped through grep/tee
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONPATH="$REPO:$PYTHONPATH"
# OpenAI key for the LLM judge: keep an existing env var, else read ~/.openai_key. Never echo it.
if [ -z "$OPENAI_API_KEY" ] && [ -f ~/.openai_key ]; then
  export OPENAI_API_KEY="$(cat ~/.openai_key)"
fi
# Uses if-blocks, not `a && b` chains: a false chain on the last line made `source env.sh` return 1, which silently
# stopped `source env.sh && ...` and `set -e` scripts.
true
