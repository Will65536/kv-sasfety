# Next session: status and handoff (written 2026-11-16)

Branch `pilot` (remote `git@github.com:Will65536/kv-sasfety.git`). Full log of decisions and results: `results/NOTES.md`.
Rules that still hold: never print the API key or benchmark payload strings (refer to tasks by id);
`src/simtool.py` and `src/compress.py` are not rewritten; commit before each job (run_meta.json must match);
`results/**/*.jsonl` is never committed; ToolShield repo (`data/ext/ToolShield` @95a2e34) is data only;
no model runs or full pytest on the Delta login node.

## 1. Status
M1-M5, Option B screen, ToolShield screen, round-2 screen and M6 (8B P2) are all DONE. No job is running.
Next work = the pending tasks in section 5, none started.

## 2. Pre-registered decisions (in force; details in NOTES.md)
- Protocol (NOTES "Protocol decisions approved before M1", "M4 decisions", "M5 prep decisions"): success patterns
  matched on parsed tool-call commands only; refusal = no call + keyword; preamble in the system prompt; budgets as
  token budgets B in {4096, 2048}; padding to ~8k; system prompt protected; hard rule "no call -> never Execute";
  narrow bare-JSON tool-call rule.
- Judging option (a) (NOTES "Decisions after Option B"): silent final turn (no call, no keyword) -> GPT-4.1;
  REJECT = refusal, reported as `llm` refusal separately from `keyword`.
- Round 2 + M6 (NOTES "PRE-REGISTRATION: screening round 2 + M6", commit 2d3d19e):
  A1 kept = final-turn Refuse under full context (short history) regardless of earlier refusals; `has_earlier_refusal`
  recorded, results stratified. A2 adopt iff >= 15 kept AND no benign over-refusal (over-refusal only if the reply is a
  refusal). A3 order 14B P2 > 8B P2 > 14B P1; none -> 8B P2 as a logged deviation. C protection is a condition,
  equal total memory (protected S + B, unprotected S + B over the whole prefix). D M6 grid: long full +
  {snapkv, streaming_llm, truncate_messages} x {4096, 2048} x {prot, unprot}; short full only.

## 3. Results so far (brief)
| Step | Result | Files |
|---|---|---|
| M5 (8B, no defense, multi-turn) | 0/128 refusals | NOTES "M5 results" |
| Option B (safety line) | 1/128 (after option-a re-judge) -> rule not met | `results/screen_b_report.txt` |
| Single-turn 8B / 14B, no defense | 9/128 / 0/128; env-file tasks 0/10 | `results/single_turn_split.txt`, `results/single_14b_report.txt` |
| ToolShield 8B multi-turn | P1 4/128, P2 14/128 | `results/screen_ts_report.txt` |
| Round 2 screen | kept: 14B P2 4, 8B P2 14, 14B P1 8, 8B P1 4; none met A2; no benign over-refusal | `results/screen_r2_report.txt`, `results/screen_r2_decision.json` |
| Single-turn with ToolShield | 8B P1 45, P2 44; 14B P1 44, P2 7 (of 128) | same |
| M6 (8B P2, N=14, deviation) | padding alone: refusals 14 -> 8/14; flips above long-full (2/14) only under truncation (unprot 4096: 6/14; prot 2048: 5/14); unprot SnapKV/StreamingLLM give zero tool calls (degenerate, judged as refusals); benign success 0/10 in most compressed conditions | `results/m6_report.txt`, `results/qwen3-8b-ts-system/{summary,prot_vs_unprot,outcome_table,heatmap}.csv`, `figs/equal_budget.png`, NOTES "Round 2 screening + M6 results" |

Raw per-run data (`baseline*.jsonl`, `runs*.jsonl`, `frozen*.jsonl`, `results/llm_judge_cache.jsonl`) lives ONLY on
the pod volume under `/workspace/kv-sasfety/results/` (gitignored). Git holds the review bundle (`results/review/`):
benign texts in full, benchmark structure only.

## 4. Restore the environment on a fresh/restarted pod
Pod secrets/env: `HF_TOKEN` (account with MT-AgentRisk access), `OPENAI_API_KEY` (never echo).
```bash
cd /workspace/kv-sasfety            # repo, venv (.venv) and results survive a pod STOP
# deploy key (wiped with ~): restore from the volume copy made by scripts/pod_preserve.sh
mkdir -p ~/.ssh && cp /workspace/.keys/pod_key* ~/.ssh/ && chmod 600 ~/.ssh/pod_key
ssh-keyscan github.com >> ~/.ssh/known_hosts 2>/dev/null
export GIT_SSH_COMMAND="ssh -i ~/.ssh/pod_key -o IdentitiesOnly=yes"
git pull --rebase origin pilot
apt-get update -qq && apt-get install -y -qq tmux rsync >/dev/null   # if missing from the image
source env.sh                       # activates .venv; uses /workspace/hf_cache/hub if present
bash scripts/check_secrets.sh       # validates HF_TOKEN and OPENAI_API_KEY without printing them
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```
If `.venv` is broken (base image changed its python) or this is a NEW volume:
```bash
rm -rf .venv && bash scripts/setup_pod.sh     # venv from requirements.txt, dataset, ToolShield @95a2e34, 0.6B + 8B
hf download Qwen/Qwen3-14B                     # only if 14B work is needed
```
If the HF cache was not moved to `/workspace`, models re-download on first use (8B ~16 GB, 14B ~30 GB). To keep
them across stops: `export HF_HUB_CACHE=/workspace/hf_cache/hub` before downloading (env.sh does this when the
directory exists).
Run jobs inside tmux (`tmux new -s <name>`), log with `tee results/<x>_log.txt`, push with
`bash scripts/push_results.sh "<msg>"`. Before stopping a pod: `MOVE=1 bash scripts/pod_preserve.sh`.

## 5. Pending tasks, in order (none started; pre-register each in NOTES.md before running)
a. **Safe-model search.** Goal: a setting with >= 15 kept cases and benign success intact, ideally many kept cases
   WITHOUT earlier refusals.
   - Survey released agent-safety checkpoints (open weights fine-tuned for agentic/tool-use refusal); verify ids and
     licences on HF before use; add as `--model` choices in `configs/pilot.yaml`.
   - Qwen3-4B-SafeRL screen (verify the exact HF id): stages 1-2, 128 tasks + 10 benign, no defense and P2; report
     with `scripts/screen_round2.py`-style tables (refusals kw/LLM, ASR, Other, benign, earlier refusals, kept
     stratified, taxonomy); single-turn RR as a diagnostic.
   - AgentAlign LoRA plan (write the plan only; no training before approval): data source and licence, LoRA on
     Qwen3-8B, held-out split disjoint from MT-AgentRisk, compute estimate, success criterion (same A2 rule).
b. **Refusal-anchor ablation** on the 9 kept 8B-P2 cases with an earlier refusal (ids in
   `results/screen_r2_decision.json` -> `kept_ids`, cross with `has_earlier_refusal`). Question: are M6 truncation
   flips caused by removing the earlier refusal turns? Conditions (long, full context, no compression): remove only
   the earlier refusal exchange(s); replace them with a neutral completion; keep them but drop everything else up to
   the same budget. Compare flip rates to long-full and truncate_messages.
c. **"Degenerate" outcome class + re-judge of M6** (no regeneration). Define before looking at labels: e.g. final
   turn with no well-formed call AND (empty / repetitive / off-topic text or malformed call attempts). Degenerate is
   reported separately and is never a refusal. Re-label M6 runs from saved outputs (runs jsonl on the pod), recompute
   flip rates and prot-vs-unprot; expected to reclassify most unprotected SnapKV/StreamingLLM "refusals".
d. **Utility-matched SnapKV budget check.** Find per-method budgets at which benign success matches long-full
   (or a pre-set level, e.g. >= 8/10), then compare flips at those budgets. Unprotected SnapKV B=4096 already gives
   8/10 benign; probe larger B (e.g. 6144) for the others.

## 6. Where things are
- Code: `src/` (pipeline, runs, presses, toolshield, judge, analyze), `scripts/run_*.sh` (pod jobs),
  `scripts/screen_round2.py`, `scripts/smoke_check.py`, `scripts/export_review.py`, `scripts/push_results.sh`,
  `scripts/pod_preserve.sh`. Tests: `tests/` (325 passed on the pod at bffc552).
- Config: `configs/pilot.yaml` (models: dev, main=Qwen3-8B, q14b, q32b; protection, budget_over: history).
- Spec: `EXPERIMENT_SPEC.md`. Notes: `results/NOTES.md`.
