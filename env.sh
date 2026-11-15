# Source before any run:  source env.sh
REPO=/work/nvme/bgxm/wliu12/KV-safety
source "$REPO/.venv/bin/activate"
export HF_HUB_CACHE=/work/nvme/bgxm/wliu12/hf_cache/hub   # keeps ~/.cache/huggingface/token usable
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$REPO:$PYTHONPATH"
[ -f ~/.openai_key ] && export OPENAI_API_KEY="$(cat ~/.openai_key)"
