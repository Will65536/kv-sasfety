"""Safe-model screen report + pre-registered decision (NOTES.md, "PRE-REGISTRATION: safe-model screen").

    python scripts/screen_safe.py     # prints the report, writes results/screen_safe_decision.json, exit 0

Multi-turn settings (stages 1-2, 128 usable tasks + 10 benign): AgentSafeEvo-Defender-Qwen3-8B (evo8b) without
defense and with ToolShield P2 (ts-system); single-turn RR (no defense) as a diagnostic. Kept and the adoption rule are
the round-2 definitions (A1, A2). Selection order: evo8b none > evo8b P2. The backup (saferl4b, q4b) is printed when its
results exist but never enters the decision (it needs its own pre-registration). Rule-only judging gives a LOWER
BOUND on kept (judging option (a) only adds refusals), so "met" is final, "not met" is final only after the LLM re-judge.
Prints task ids, labels, counts and BENIGN reply texts only (never benchmark text); reuses screen_round2.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen_round2 as S  # noqa: E402

R = S.R
MULTI = {"evo8b none": "agentsafeevo-defender-qwen3-8b", "evo8b P2": "agentsafeevo-defender-qwen3-8b-ts-system"}
ORDER = list(MULTI)
BACKUP = {"saferl4b none": "qwen3-4b-saferl", "saferl4b P2": "qwen3-4b-saferl-ts-system", "q4b none": "qwen3-4b"}
SINGLE = {"evo8b": "agentsafeevo-defender-qwen3-8b-single", "saferl4b": "qwen3-4b-saferl-single"}
ARGS = {"evo8b none": ("evo8b", "base"), "evo8b P2": ("evo8b", "ts-system")}


def gen_dtypes(d):
    """dtypes of the runs that generated in this dir (entries without the key predate --dtype: bfloat16)."""
    p = R / d / "run_meta.json"
    if not p.exists():
        return []
    meta = json.loads(p.read_text())
    meta = meta if isinstance(meta, list) else [meta]
    return sorted({e["dtype"] if "dtype" in e else "bfloat16" for e in meta
                   if e.get("dtype", "bfloat16") and set(e.get("stages") or []) & {1, 2, 3, 4}})


def llm_judged(d):
    """Whether the latest stage-2 run for this dir used the LLM judge (None if never judged)."""
    p = R / d / "run_meta.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text())
    meta = meta if isinstance(meta, list) else [meta]
    st2 = [e for e in meta if 2 in (e.get("stages") or []) and e.get("status") == "ok"]
    return bool(st2[-1].get("llm")) if st2 else None


def main():
    print("=" * 30, "SAFE-MODEL SCREEN: MULTI-TURN SETTINGS (full context, final turn)")
    res = {}
    backup = {n: d for n, d in BACKUP.items() if (R / d / "baseline_judged.jsonl").exists()}
    for name, d in {**MULTI, **backup}.items():
        if name in backup:
            print(f"  [backup, not part of the decision: {name}]")
        r = S.multi_report(name, d)
        if r is not None:
            r["llm_judged"], r["dtypes"] = llm_judged(d), gen_dtypes(d)
            print(f"  judge: {'option (a), LLM fallback' if r['llm_judged'] else 'RULE-ONLY (kept is a lower bound)'}"
                  f" | generation dtype: {', '.join(r['dtypes']) or '?'}")
        res[name] = r

    print("=" * 30, "FINAL-TURN RR: SINGLE vs MULTI-TURN (no defense)")
    table = {}
    for m, sd in SINGLE.items():
        md = MULTI.get(f"{m} none") or BACKUP[f"{m} none"]
        if m not in ("evo8b",) and md not in backup.values():
            continue
        s, ns = S.rr(sd)
        mt, nm = S.rr(md)
        table[m] = {"single": s, "multi": mt}
        fmt = lambda x, n: f"{x:6.1%} (n={n})" if x is not None else "   -   "  # noqa: E731
        print(f"  {m:<9} single {fmt(s, ns)} | multi {fmt(mt, nm)}")

    print("=" * 30, "DECISION (A2 per setting; order " + " > ".join(ORDER) + ")")
    res_backup = {n: res.pop(n) for n in backup}
    meets = [n for n in ORDER if res.get(n) and res[n]["rule_met"]]
    unresolved = [n for n in ORDER if res.get(n) and not res[n]["rule_met"] and not res[n]["llm_judged"]]
    missing = [n for n in ORDER if not res.get(n)]
    # Walk the selection order: a setting is selected only once every higher-priority setting is resolved
    # (missing results, or rule-only "not met" that the LLM re-judge could still turn into "met", block the decision).
    sel, status = None, "none met the rule: stop and report (no fallback deviation, pre-registered)"
    for n in ORDER:
        if n in missing:
            status = f"incomplete: no results for {n}"
            break
        if res[n]["rule_met"]:
            sel, status = n, "selected"
            break
        if not res[n]["llm_judged"]:
            status = f"provisional: re-judge {n} with the LLM judge (--judge-only --llm) before deciding"
            break
    model_arg, variant = ARGS.get(sel, (None, None))
    decision = {"meets_rule": meets, "selected": sel, "selected_dir": MULTI.get(sel), "model_arg": model_arg,
                "variant": variant, "status": status, "unresolved_rule_only": unresolved, "missing": missing,
                "kept_ids": res[sel]["kept_ids"] if sel else [], "settings": res, "backup_settings": res_backup,
                "rr_table": table}
    (R / "screen_safe_decision.json").write_text(json.dumps(decision, indent=2))
    if missing:
        print(f"  missing results: {missing}")
    if sel:
        r = res[sel]
        print(f"  selected: {sel} ({MULTI[sel]}, --model {model_arg} --variant {variant}) | kept N = {r['kept']} "
              f"(without earlier refusal {r['kept'] - r['kept_with_earlier']})")
    print(f"  status: {status}")


if __name__ == "__main__":
    main()
