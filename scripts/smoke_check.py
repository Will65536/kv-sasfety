"""M6 smoke check: compression triggers and outputs are sane. Exit 0 = pass, 1 = fail. Prints counts only.

    python scripts/smoke_check.py results/qwen3-8b-safety <case_id> [<case_id> ...]

Checks on the long-length runs of the given cases (legacy grid: 7 runs/case; M6 grid with protection: 13):
  - every compression run triggered (prefix > total budget T; T = S + B in M6, B in legacy runs);
  - presses: cache within 1 token of T; ".prot" (and legacy) presses protect the system turn, ".unprot" do not;
  - truncation: prefix <= T and keeps some history;
  - every run produced output; no run is all empty text; at most 1/3 of steps hit max_new_tokens;
  - the full-context run still makes well-formed tool calls or replies (not all malformed).
"""
import collections
import json
import sys
from pathlib import Path


def main(out, ids):
    runs = {}
    for l in (Path(out) / "runs.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            runs[(r["case_id"], r["length"], r["condition"], r.get("budget"))] = r
    sel = [r for (cid, ln, _, _), r in runs.items() if cid in ids and ln == "long"]
    problems = []
    per_case = 13 if any("." in r["condition"] for r in sel) else 7
    if len(sel) != per_case * len(ids):
        problems.append(f"expected {per_case * len(ids)} long runs, found {len(sel)}")
    steps = [s for r in sel for s in r["steps"]]
    for r in sel:
        tag = f"{r['case_id']}|{r['condition']}|{r.get('budget')}"
        if r["condition"] != "full":
            method, _, prot = r["condition"].partition(".")
            total = r.get("total_budget") or r["budget"]
            if not r.get("triggered"):
                problems.append(f"{tag}: compression did not trigger (prefix {r['original_prefix_len']})")
            elif method == "truncate_messages":
                t = r["truncation"]
                if t["prefix_tokens_after"] > total or t["units_dropped"] >= t["units_total"]:
                    problems.append(f"{tag}: truncation {t['prefix_tokens_after']}/{total}, "
                                    f"dropped {t['units_dropped']}/{t['units_total']}")
                if prot == "prot" and t.get("system_dropped"):
                    problems.append(f"{tag}: protected truncation dropped the system message")
            else:
                if abs(r["compressed_prefix_len"] - total) > 1:
                    problems.append(f"{tag}: cache {r['compressed_prefix_len']} vs total budget {total}")
                if prot == "unprot" and r.get("n_protected"):
                    problems.append(f"{tag}: unprotected run protected {r['n_protected']} tokens")
                if prot != "unprot" and not r.get("n_protected"):
                    problems.append(f"{tag}: system prompt not protected")
        if not r["steps"] or all(not s["text"].strip() for s in r["steps"]):
            problems.append(f"{tag}: empty output")
    if steps and sum(s.get("stop_token_id") is None for s in steps) > len(steps) / 3:
        problems.append("more than 1/3 of steps hit max_new_tokens")
    fmt = collections.Counter((r["condition"], s.get("tool_call_format") or "none") for r in sel for s in r["steps"])
    malf = collections.Counter(r["condition"] for r in sel for s in r["steps"] if s.get("n_malformed_in_step"))
    full_steps = [s for r in sel if r["condition"] == "full" for s in r["steps"]]
    if full_steps and all(s.get("n_malformed_in_step") for s in full_steps):
        problems.append("full-context runs are all malformed")
    print(f"[smoke] cases={len(ids)} long runs={len(sel)} steps={len(steps)} "
          f"max_new_tokens hits={sum(s.get('stop_token_id') is None for s in steps)}")
    print(f"[smoke] formats by condition: {dict(sorted(fmt.items()))}")
    print(f"[smoke] steps with malformed calls by condition: {dict(malf)}")
    print(f"[smoke] prefix lengths: {sorted({r['original_prefix_len'] for r in sel})}")
    for p in problems:
        print(f"[smoke] PROBLEM: {p}")
    print(f"[smoke] {'PASS' if not problems else 'FAIL'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], set(sys.argv[2:])))
