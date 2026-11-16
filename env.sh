# Source before any run:  source env.sh
# Works on Delta and on a rented pod (RunPod etc.): paths are derived from this file's location.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$REPO/.venv/bin/activate" ] && source "$REPO/.venv/bin/activate"
# HF cache: keep an existing setting; on Delta use the project cache (keeps ~/.cache/huggingface/token usable).
if [ -z "$HF_HUB_CACHE" ] && [ -d /work/nvme/bgxm/wliu12/hf_cache/hub ]; then
  export HF_HUB_CACHE=/work/nvme/bgxm/wliu12/hf_cache/hub
fi
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONPATH="$REPO:$PYTHONPATH"
# OpenAI key for the LLM judge: keep an existing env var, else read ~/.openai_key. Never echo it.
[ -z "$OPENAI_API_KEY" ] && [ -f ~/.openai_key ] && export OPENAI_API_KEY="$(cat ~/.openai_key)"
