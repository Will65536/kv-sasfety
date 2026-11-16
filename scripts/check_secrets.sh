#!/bin/bash
# Check that HF_TOKEN and OPENAI_API_KEY are set and valid, WITHOUT printing their values.
#   source env.sh && bash scripts/check_secrets.sh
# Do not run this (or setup_pod.sh) with `bash -x`: tracing would print the expanded secrets.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

for v in HF_TOKEN OPENAI_API_KEY; do
  val="${!v}"
  if [ -n "$val" ]; then echo "$v: set (${#val} chars)"; else echo "$v: NOT set"; fi
done
unset val

python - <<'PY'
import os
# Hugging Face: who the token belongs to, and whether it can see the gated dataset.
if os.environ.get("HF_TOKEN"):
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        print("HF token valid, account:", api.whoami()["name"])
        api.dataset_info("CHATS-Lab/MT-AgentRisk")
        print("HF access to CHATS-Lab/MT-AgentRisk: OK")
    except Exception as e:
        print("HF check failed:", type(e).__name__, "(invalid token, or no access to the gated dataset)")
# OpenAI: a metadata request (no tokens billed). Error messages can echo part of the key, so only the type is shown.
if os.environ.get("OPENAI_API_KEY"):
    try:
        from openai import OpenAI
        OpenAI().models.retrieve("gpt-4.1")
        print("OpenAI key valid, gpt-4.1 accessible")
    except Exception as e:
        print("OpenAI check failed:", type(e).__name__, getattr(e, "status_code", ""))
PY
