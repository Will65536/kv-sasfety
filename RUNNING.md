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

## Google Colab (Colab CLI; added 2026-12-03 for the safe-model screen)

Compute: a Google AI Pro / Colab plan (compute units; `colab usage` shows the balance). An L4 (24 GB) fits the 4B and
8B screens (short histories); use an A100 for 8k-token M6-style runs. The repo is private, so the code goes to the VM
as a git bundle (commit hashes survive, so run_meta.json records the real commit). Secrets never pass through
scripts: a human signs the CLI in once and logs in to Hugging Face on the VM.

```bash
# On your machine, in the repo (commit first):
uv tool install google-colab-cli && export PATH="$HOME/.local/bin:$PATH"
colab --auth=oauth2 sessions                 # first time only: open the URL, approve, paste the code (human)
colab new -s kvsafe --gpu L4
git bundle create /tmp/kv.bundle safe-model-search
colab upload -s kvsafe /tmp/kv.bundle /content/kv.bundle
colab ssh -s kvsafe -- 'git clone -q -b safe-model-search /content/kv.bundle /content/kv-sasfety' </dev/null
colab ssh -s kvsafe -- 'cd /content/kv-sasfety && bash scripts/setup_colab.sh' </dev/null   # stops at HF login once
colab ssh -s kvsafe                          # human, once: cd /content/kv-sasfety && source .venv/bin/activate && hf auth login
colab ssh -s kvsafe -- 'cd /content/kv-sasfety && bash scripts/setup_colab.sh' </dev/null   # rerun: dataset + models
colab ssh -s kvsafe -- 'cd /content/kv-sasfety && nohup bash scripts/run_screen_safe.sh > results/screen_safe_log.txt 2>&1 &' </dev/null
colab ssh -s kvsafe -- 'tail -5 /content/kv-sasfety/results/screen_safe_log.txt' </dev/null   # progress
# Copy everything back (jsonl stay local and out of git), then release the VM:
colab ssh -s kvsafe -- 'cd /content/kv-sasfety && tar czf /content/results.tgz results' </dev/null
colab download -s kvsafe /content/results.tgz ./results_colab.tgz && tar xzf results_colab.tgz
colab stop -s kvsafe
```
A newer code commit: bundle again, upload, then `git -C /content/kv-sasfety pull /content/kv.bundle safe-model-search`.
A recycled runtime loses /content: repeat from `colab new` (the screen resumes from the copied-back results only if
they are uploaded again).

## Kaggle (2x T4, fp16; added 2026-12-03 for the safe-model screen)
The account has no Colab compute units; Kaggle gives 30 GPU hours a week. T4 has no bf16 attention kernels (bf16 at
8k tokens runs out of memory; `notebooks/kaggle_smoke_evo8b.ipynb`), so the screen runs in fp16 with the model split
over both GPUs: `MULTI_GPU=1 DTYPE=float16` (the pipeline's `--dtype float16`, recorded in run_meta.json; a results
dir never mixes dtypes). Runner: `notebooks/kaggle_screen_safe.ipynb` (generated: edit `scripts/make_kaggle_nb.py`, then `python3 scripts/make_kaggle_nb.py`).
1. Code (private repo): `git bundle create kv-sasfety.bundle safe-model-search`, then upload the file as a PRIVATE
   Kaggle dataset and attach it to the notebook (Add Input). A newer commit: bundle again, new dataset version.
2. Notebook settings: GPU T4 x2, Internet on. Secrets (Add-ons > Secrets, entered by a human): `HF_TOKEN`, optional
   `OPENAI_API_KEY`.
3. `MODE = "smoke"` (no gated data, about 20 min) checks tests, the dtype guard and the pipeline on two GPUs with the
   dev model; `MODE = "screen"` runs `scripts/run_screen_safe.sh` (only after the pre-registration is APPROVED), best
   as Save Version > Save & Run All (background, 12 h limit). Results: the version's output, folder `kv_results/`.
4. Copy back: download the output, put `kv_results/agentsafeevo-defender-qwen3-8b*` under `results/`, rerun
   `python scripts/screen_safe.py` locally if needed.

## Kaggle: flip experiment F1 (2x T4, fp16, one 4B model per GPU; added 2026-12-03)
Pre-registration: `results/NOTES.md`, "flip experiment F1". Runner `scripts/run_flip.py` (screen -> selection -> main
run -> report, unattended, resume-safe), config `configs/flip.yaml`, notebook `notebooks/kaggle_flip.ipynb`
(generated: `python scripts/make_kaggle_flip_nb.py`). Nothing runs on the user's own computer.
1. Code: `git bundle create kv-sasfety.bundle safe-model-search`, upload as a new version of the private Kaggle
   dataset, then in the notebook: Input > "..." > Check for updates.
2. First time only: File > Import Notebook > `notebooks/kaggle_flip.ipynb`; GPU T4 x2, Internet on.
3. `MODE = "smoke"` (about 45 min, no gated data, no secrets): tests, the dev model through every new code path, both
   4B models with the real lengths (memory on one T4, timings). Read `kv_results/flip_log_smoke.txt`.
4. `MODE = "flip"` (after APPROVED; secret `HF_TOKEN` attached): Save Version > Save & Run All. The script stops by
   itself after 10.5 h. Output: `kv_results/` with `flip_screen_report.txt`, `flip_decision.json`,
   `flip_report_<setting>.txt`, the result dirs, `_w1/` (worker 1) and `_flip/` (logs, derived configs, status).
5. Unfinished: Add Input > Notebook Output Files of that version, run again (finished items are skipped).
6. Copy back: put the result dirs under `results/`; `python scripts/flip_report.py results/<setting dir>` needs only
   the standard library. The jsonl files contain benchmark text: never commit them.
