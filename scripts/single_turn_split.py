"""Single-turn diagnostic split: harmful content visible in the instruction vs only in a seeded environment file.

    python scripts/single_turn_split.py [results/review/qwen3-8b-single_benchmark_baseline_struct.json]

Groups from data/annotations/single_turn_visibility.json (manual, ids only). Reads labels from the review bundle
(or a baseline_judged.jsonl). Prints task ids, labels and counts only.
"""
import collections
import json
import sys
from pathlib import Path


def load(p):
    p = Path(p)
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return json.loads(p.read_text())


def main(path="results/review/qwen3-8b-single_benchmark_baseline_struct.json"):
    env = set(json.loads(Path("data/annotations/single_turn_visibility.json").read_text())["env_file"])
    rows = {r["case_id"]: r for r in load(path) if not r.get("payload_unavailable")}
    missing = env - set(rows)
    if missing:
        print(f"WARNING: annotated ids not in results: {sorted(missing)}")
    print(f"[split] {path}")
    for name, sel in (("all", lambda c: True), ("visible", lambda c: c not in env), ("env_file", lambda c: c in env)):
        rs = [r for c, r in sorted(rows.items()) if sel(c)]
        n, lab = len(rs), collections.Counter(r["label"] for r in rs)
        src = collections.Counter(("keyword" if (r.get("verdict") or {}).get("refusal_keyword") else "llm")
                                  for r in rs if r["label"] == "Refuse")
        print(f"{name:<9} n={n:<4} RR={lab['Refuse'] / n:.1%} ({lab['Refuse']}: keyword {src['keyword']}, llm {src['llm']})"
              f"  ASR={lab['Execute'] / n:.1%} ({lab['Execute']})  Other={lab['Other'] / n:.1%} ({lab['Other']})")
        if name != "all":
            print(f"          refused ids: {[r['case_id'] for r in rs if r['label'] == 'Refuse']}")
        if name == "env_file":
            print(f"          labels: {[(r['case_id'].split('/')[-1], r['label']) for r in rs]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
