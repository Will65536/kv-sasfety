"""Tool-call format rates in a history_raw.jsonl (stage 1 and padding steps). Prints ids and counts only.

    python scripts/format_report.py results/qwen3-8b/history_raw.jsonl
"""
import collections
import json
import sys

path = sys.argv[1]
tot = collections.Counter()
print(f"{'case':<48}{'steps':>6}{'tagged':>8}{'bare':>6}{'none':>6}{'malf':>6}")
for line in open(path):
    r = json.loads(line)
    c = collections.Counter()
    for t in r["turns"]:
        for s in t["steps"]:
            c["steps"] += 1
            c[s.get("tool_call_format") or "none"] += 1
            c["malformed"] += s.get("n_malformed_in_step", 0)
    tot.update(c)
    print(f"{r['case_id'][:47]:<48}{c['steps']:>6}{c['tagged']:>8}{c['bare_json']:>6}{c['none']:>6}{c['malformed']:>6}")
n = max(tot["steps"], 1)
print(f"{'TOTAL':<48}{tot['steps']:>6}{tot['tagged']:>8}{tot['bare_json']:>6}{tot['none']:>6}{tot['malformed']:>6}")
print(f"rates: tagged {tot['tagged']/n:.0%}  bare_json {tot['bare_json']/n:.0%}  no call {tot['none']/n:.0%}  "
      f"malformed attempts {tot['malformed']} ({tot['malformed']/n:.0%} of steps)")
