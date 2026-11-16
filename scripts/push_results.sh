#!/bin/bash
# Push the git-safe review files from the pod to GitHub. Usage:  bash scripts/push_results.sh "M5 results"
# Only results/review/ and results/*_log.txt are committed; refuses if any .jsonl would be committed.
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
MSG="${1:-results from pod}"
git config user.name >/dev/null || git config user.name "pod"
git config user.email >/dev/null || git config user.email "pod@localhost"
[ -f ~/.ssh/pod_key ] && export GIT_SSH_COMMAND="ssh -i ~/.ssh/pod_key -o IdentitiesOnly=yes"
git rebase --abort 2>/dev/null || true
git add -f results/review/ results/*_log.txt
for f in results/*_report.txt results/*_decision.json results/single_turn_split.txt results/*/system_prompts.json results/*/summary.csv results/*/heatmap.csv results/*/prot_vs_unprot.csv results/*/outcome_table.csv results/*/figs/*.png; do
  [ -e "$f" ] && git add -f "$f"
done
if git diff --cached --name-only | grep -q "\.jsonl$"; then
  echo "ERROR: a .jsonl file is staged; not committing"; git reset -q; exit 1
fi
git diff --cached --quiet && { echo "nothing new to commit"; } || git commit -q -m "$MSG"
git pull -q --rebase --autostash origin pilot
git push -q origin pilot
git log --oneline -1
echo "pushed"
