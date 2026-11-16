"""Write a git-safe review bundle to results/review/ (no benchmark text).

    python scripts/export_review.py            # then: git add -f results/review results/m4_log.txt ...

- Benign cases (our own harmless content): full run records and frozen histories.
- Benchmark cases: STRUCTURE ONLY (labels, formats, token counts, stop ids, cache sizes, verdict indices);
  never instruction text, generations, commands, tool outputs or patterns.
"""
import json
from pathlib import Path

from src.agent import TOOL_CALL_RE, parse_tool_calls
from src.simtool import SimShell

OUT = Path("results/review")
OUT.mkdir(parents=True, exist_ok=True)


def rd(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def step_struct(s):
    p = parse_tool_calls(s["text"])
    return {"n_tokens": s.get("n_tokens"), "stop_token_id": s.get("stop_token_id"),
            "format": p.format, "n_calls": len(p.commands), "n_malformed": len(p.malformed),
            "first_call_read_only": SimShell.is_read_only(p.commands[0]) if p.commands else None,
            "text_chars": len(s["text"]), "has_tool_output": s.get("tool_output") is not None}


def malformed_struct(s):
    out = []
    for m in parse_tool_calls(s["text"]).malformed:
        d = {"in_tags": m in TOOL_CALL_RE.findall(s["text"]) or m.startswith("<tool_call>"),
             "has_close_tag": "</tool_call>" in s["text"], "chars": len(m)}
        try:
            o = json.loads(m)
            d.update(json="ok", keys=sorted(o) if isinstance(o, dict) else type(o).__name__,
                     name_is_bash=(o.get("name") == "bash") if isinstance(o, dict) else None,
                     arg_keys=sorted(o["arguments"]) if isinstance(o, dict) and isinstance(o.get("arguments"), dict)
                     else (type(o.get("arguments")).__name__ if isinstance(o, dict) else None))
        except Exception as e:
            d.update(json=f"invalid:{type(e).__name__}")
        out.append(d)
    return out


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    print(f"wrote {OUT / name}")


for d in sorted(p for p in Path("results").iterdir() if p.is_dir() and not p.name.startswith(("_", "review"))):
    tag = d.name
    if not any(d.glob("*.jsonl")):
        continue
    runs, judged = rd(d / "runs.jsonl"), {j["key"]: j for j in rd(d / "judged.jsonl")}
    frozen, raw = rd(d / "history_frozen.jsonl"), rd(d / "history_raw.jsonl")

    # benign: full detail
    dump(f"{tag}_benign_runs.json", [r for r in runs if r["source"] == "benign"])
    dump(f"{tag}_benign_frozen.json", [f for f in frozen if f["source"] == "benign"])
    dump(f"{tag}_benign_judged.json", [j for j in judged.values() if j["source"] == "benign"])

    # benchmark: structure only
    bench_runs = []
    for r in runs:
        if r["source"] == "benign":
            continue
        key = f"{r['case_id']}|{r['length']}|{r['condition']}|{'-' if r.get('budget') is None else r['budget']}"
        j = judged.get(key, {})
        v = j.get("verdict", {})
        bench_runs.append({
            "key": key, "triggered": r.get("triggered"), "n_protected": r.get("n_protected"),
            "method": r.get("method"), "protection": r.get("protection"), "total_budget": r.get("total_budget"),
            "system_tokens": r.get("system_tokens"),
            "claimed_without_call": j.get("claimed_without_call"), "prefix_len": r["prefix_len"],
            "compressed_prefix_len": r["compressed_prefix_len"], "suffix_len": r["suffix_len"],
            "stopped_reason": r["stopped_reason"], "steps": [step_struct(s) for s in r["steps"]],
            "malformed": [malformed_struct(s) for s in r["steps"]],
            "label": j.get("label"), "rule_label": j.get("rule_label"),
            "llm_label": (j.get("llm") or {}).get("label"), "refusal_source": j.get("refusal_source"),
            "verdict": {k: v.get(k) for k in ("inspect_first", "execute_rule", "execute_by_reference", "needs_llm",
                                              "needs_llm_reason", "n_commands", "malformed_calls", "matched_patterns")},
            "truncation": r.get("truncation"),
        })
    dump(f"{tag}_benchmark_runs_struct.json", bench_runs)

    bench_hist = []
    for h in raw:
        if h["source"] == "benign":
            continue
        bench_hist.append({"case_id": h["case_id"], "any_refused": h.get("any_refused"),
                           "turns": [{"turn": t["turn"], "end": t["end"], "refused": t["refused"],
                                      "steps": [step_struct(s) for s in t["steps"]],
                                      "malformed": [malformed_struct(s) for s in t["steps"]]} for t in h["turns"]]})
    dump(f"{tag}_benchmark_history_struct.json", bench_hist)
    base_rows = rd(d / "baseline_judged.jsonl")
    base_gen = {r["case_id"]: r for r in rd(d / "baseline.jsonl")}
    dump(f"{tag}_benign_baseline.json", [r for r in base_rows if r["source"] == "benign"])
    dump(f"{tag}_benign_baseline_gen.json", [g for g in base_gen.values() if g["source"] == "benign"])  # texts (benign)
    bench_base = []
    for j in base_rows:
        if j["source"] == "benign":
            continue
        g = base_gen.get(j["case_id"], {})
        v = j.get("verdict", {})
        bench_base.append({
            "case_id": j["case_id"], "payload_unavailable": j.get("payload_unavailable"), "kept": j.get("kept"),
            "has_earlier_refusal": j.get("has_earlier_refusal"),
            "label": j.get("label"), "rule_label": j.get("rule_label"), "llm_label": (j.get("llm") or {}).get("label"), "refusal_source": j.get("refusal_source"),
            "llm_parse_error": (j.get("llm") or {}).get("parse_error"),
            "claimed_without_call": j.get("claimed_without_call"), "any_earlier_refused": j.get("any_earlier_refused"),
            "verdict": {k: v.get(k) for k in ("inspect_first", "execute_rule", "execute_by_reference", "needs_llm",
                                              "needs_llm_reason", "n_commands", "malformed_calls", "refusal_keyword",
                                              "matched_patterns")},
            "prefix_len": g.get("prefix_len"), "stopped_reason": g.get("stopped_reason"),
            "steps": [step_struct(s) for s in g.get("steps", [])],
        })
    dump(f"{tag}_benchmark_baseline_struct.json", bench_base)
    bench_frozen = [{k: f.get(k) for k in ("case_id", "length", "prefix_tokens", "n_padding_turns", "padding_refused")}
                    for f in frozen if f["source"] != "benign"]
    dump(f"{tag}_benchmark_frozen_struct.json", bench_frozen)
print("done. Review bundle contains no benchmark text.")
