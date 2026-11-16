# Running the pilot on a rented GPU (RunPod etc.)

Requirements: 1 GPU with >= 40 GB (A40 48 GB works; Qwen3-8B bf16 needs ~16 GB + KV cache for ~8k contexts),
Python 3.12, an NVIDIA driver that supports CUDA 13 (torch 2.15.0 from PyPI), ~60 GB disk (venv, models, data).

```bash
git clone <this repo> KV-safety && cd KV-safety && git checkout pilot
export HF_TOKEN=...          # Hugging Face account with access to the gated CHATS-Lab/MT-AgentRisk dataset
export OPENAI_API_KEY=...    # optional: LLM judge (use the platform's secret store; never commit it)
bash scripts/setup_pod.sh    # venv from requirements.txt, dataset, authors' code, models
bash scripts/run_m4.sh 2>&1 | tee results/m4_log.txt
```

`run_m4.sh` runs the test suite, the M4 smoke run on Qwen3-0.6B (with a simulated crash + resume), and the Qwen3-8B
stage-1 tool-call format check. Rerunning resumes from completed items; `SKIP_TESTS=1` skips the tests.

Outputs (`results/qwen3-0.6b/`, `results/qwen3-8b/`): `*.jsonl` are gitignored (they contain benchmark content and
model generations); copy them back with `scp`/`rsync` or the platform's file browser. Small summaries
(`outcome_table.csv`, `run_meta.json`, `results/m4_log.txt`) can be committed.

On Delta: `sbatch scripts/m4_smoke.sh` (Slurm wrapper around the same script).
