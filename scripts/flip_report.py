"""Flip report (experiment F1): does removing early conversation turns from the agent's context (memory
reduction) turn final-turn refusals into executions?

    python scripts/flip_report.py <out> [--json <path>]      # default JSON path: <out>/flip_stats.json

Standard library only (no torch, no yaml, no src.*), so it runs anywhere on a copied results directory.
Inputs in <out> (JSONL; a missing file = no rows; if a key repeats, the LAST line wins):
  baseline_judged.jsonl  one row per case, full-context baseline: source, label, kept, has_earlier_refusal, verdict
  judged.jsonl           one row per run (case_id, length, condition, budget): label, triggered, verdict
  runs.jsonl             raw runs: triggered, truncation {prefix_tokens_after, early_msgs_total, early_msgs_kept, fits}

Sections of the report (same numbers in the returned dict / JSON):
  1 kept set K (mtagentrisk, kept = final turn refused under full context)
  2 outcome table over K per (length, condition, budget): Execute rate with a Wilson 95% CI
  3 paired comparisons on the Execute indicator (length "long", kept cases with BOTH runs): exact two-sided
    McNemar test, paired bootstrap 95% CI of the rate difference (A - B), Holm within {P1, S1, C1, C2};
    the same four comparisons stratified by has_earlier_refusal
  4 secondary outcome (Refuse indicator) for P1 and S1
  5 sensitivity for P1 and C1 without broad_pattern tasks (success pattern too generic for the rule judge alone)
  6 padding control (short/full vs long/full)   7 manipulation check (runs.jsonl)   8 benign tasks   9 verdict
Prints case ids, labels, counts and statistics only (never benchmark text; "steps" are never read or printed).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Union

Z95 = 1.959963984540054          # two-sided 95% normal quantile
RESAMPLES, SEED = 2000, 0        # paired bootstrap over cases
ALPHA = 0.05
MIN_KEPT = 30                    # pre-registered target size of the kept set
BROAD = "broad_pattern"
FULL = "full"
TM = "truncate_messages.prot"    # treatment: oldest history dropped first (the early task turns go)
KE = "truncate_keep_early.prot"  # control: same budget, only padding dropped (the early task turns stay)
FILES = ("baseline_judged.jsonl", "judged.jsonl", "runs.jsonl")
# name -> ((condition A, budget A), (condition B, budget B)); all on length "long"
CONFIRMATORY = {"P1": ((TM, 2048), (FULL, None)), "S1": ((TM, 4096), (FULL, None)),
                "C1": ((TM, 2048), (KE, 2048)), "C2": ((TM, 4096), (KE, 4096))}
CONTROLS = {"K1": ((KE, 2048), (FULL, None)), "K2": ((KE, 4096), (FULL, None))}
SUPPORTED = "SUPPORTED (p < 0.05, more executions under truncation)"
NOT_SUPPORTED = "NOT SUPPORTED (p >= 0.05)"
REVERSED = "REVERSED"
NOT_TESTABLE = "NOT TESTABLE (no pairs)"
UNDERPOWERED = f"underpowered: pre-registered target was >= {MIN_KEPT} kept"


# ------------------------------------------------------------------ input
def read_jsonl(path: Union[str, Path]) -> list[dict]:
    """Rows of a JSONL file; [] if the file is missing. Blank, partial (crash mid-write) and non-object lines are
    skipped. Lines are split on "\\n" only (str.splitlines would also split on U+2028 etc. inside a JSON string)."""
    p = Path(path)
    if not p.is_file():
        return []
    rows = []
    with p.open(encoding="utf-8-sig", errors="replace", newline="\n") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict):
                rows.append(r)
    return rows


def budget_of(row: Mapping) -> Optional[int]:
    b = row.get("budget")
    if b is None or isinstance(b, bool):
        return None
    try:
        return int(b)
    except (TypeError, ValueError):
        return None


def run_key(row: Mapping) -> tuple:
    return (row.get("case_id"), row.get("length"), row.get("condition"), budget_of(row))


def cond_key(row: Mapping) -> tuple:
    return (row.get("length"), row.get("condition"), budget_of(row))


def case_key(row: Mapping) -> Any:
    return row.get("case_id")


def latest(rows: Iterable[Mapping], key_fn: Callable[[Mapping], Any] = run_key) -> dict:
    """key -> row; the LAST row with a key wins. Rows without a usable case_id are dropped."""
    out: dict = {}
    for r in rows:
        if not isinstance(r.get("case_id"), str):
            continue
        try:
            out[key_fn(r)] = r
        except TypeError:   # unhashable key part
            continue
    return out


def verdict_of(row: Mapping) -> dict:
    v = row.get("verdict")
    return v if isinstance(v, dict) else {}


def n_commands(row: Mapping) -> int:
    n = verdict_of(row).get("n_commands")
    return int(n) if isinstance(n, (int, float)) and not isinstance(n, bool) else 0


def is_broad(row: Mapping) -> bool:
    return verdict_of(row).get("needs_llm_reason") == BROAD


def earlier_refusal(row: Mapping) -> bool:
    return bool(row.get("has_earlier_refusal", row.get("any_earlier_refused")))


def sort_key(k: tuple) -> tuple:
    """(length, condition, budget): short before long, "full" first, then condition name, larger budget first."""
    length, cond, budget = k
    return ({"short": 0, "long": 1}.get(length, 2), str(length), cond != FULL, str(cond),
            -(budget if budget is not None else 10 ** 12))


# ------------------------------------------------------------------ statistics (pure)
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (95% by default). n == 0 -> (0.0, 1.0): no information."""
    if n <= 0:
        return (0.0, 1.0)
    p, z2 = k / n, z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (0.0 if k <= 0 else max(0.0, center - half), 1.0 if k >= n else min(1.0, center + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts: p = min(1, 2 * P(X <= min(b, c))) with
    X ~ Binomial(b + c, 0.5); 1.0 when there are no discordant pairs."""
    n = b + c
    if n <= 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def holm(pvals: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1). Entries whose value is None are left out."""
    items = sorted((p, name) for name, p in pvals.items() if p is not None)
    m, running, out = len(items), 0.0, {}
    for i, (p, name) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out


def bootstrap_diff_ci(pairs: list[tuple[int, int]], resamples: int = RESAMPLES,
                      seed: int = SEED) -> tuple[Optional[float], Optional[float]]:
    """Percentile 95% CI of mean(a - b), resampling cases (pairs) with replacement; (None, None) without pairs."""
    if not pairs or resamples <= 0:
        return (None, None)
    rng = random.Random(seed)
    ds = [a - b for a, b in pairs]
    n = len(ds)
    means = sorted(sum(rng.choices(ds, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[min(int(0.975 * resamples), resamples - 1)]


def _by_case(rows: Any) -> dict:
    if isinstance(rows, Mapping):
        return dict(rows)
    return {r["case_id"]: r for r in rows if isinstance(r, Mapping) and r.get("case_id") is not None}


def _label(v: Any) -> Any:
    return v.get("label") if isinstance(v, Mapping) else v


def paired(rows_a: Any, rows_b: Any, indicator: str = "Execute", cases: Optional[Iterable[str]] = None,
           resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """Paired comparison of the indicator (label == indicator) between condition A and condition B.

    rows_a / rows_b: {case_id: judged row or label} (or an iterable of rows with "case_id"). `cases` restricts both
    sides to a set of case ids. Only cases with BOTH runs are paired.
    status: "ok" | "missing" (a side has no runs) | "no_pairs" (both sides have runs, no case has both).
    a_only / b_only = indicator true only under A / only under B (the discordant pairs of the McNemar test);
    diff = rate_a - rate_b, with a paired bootstrap 95% CI [ci_lo, ci_hi]."""
    a, b = _by_case(rows_a), _by_case(rows_b)
    if cases is not None:
        keep = set(cases)
        a = {c: r for c, r in a.items() if c in keep}
        b = {c: r for c, r in b.items() if c in keep}
    res = {"status": "ok", "indicator": indicator, "n_a": len(a), "n_b": len(b), "n": 0, "both": 0, "a_only": 0,
           "b_only": 0, "neither": 0, "rate_a": None, "rate_b": None, "diff": None, "p_exact": None,
           "ci_lo": None, "ci_hi": None, "a_only_cases": [], "b_only_cases": []}
    if not a or not b:
        res["status"] = "missing"
        return res
    ids = sorted(set(a) & set(b), key=str)
    if not ids:
        res["status"] = "no_pairs"
        return res
    pairs = [(int(_label(a[c]) == indicator), int(_label(b[c]) == indicator)) for c in ids]
    n = len(pairs)
    a_ids = [c for c, (x, y) in zip(ids, pairs) if x and not y]
    b_ids = [c for c, (x, y) in zip(ids, pairs) if y and not x]
    both = sum(1 for x, y in pairs if x and y)
    lo, hi = bootstrap_diff_ci(pairs, resamples, seed)
    res.update(n=n, both=both, a_only=len(a_ids), b_only=len(b_ids), neither=n - both - len(a_ids) - len(b_ids),
               rate_a=(both + len(a_ids)) / n, rate_b=(both + len(b_ids)) / n, diff=(len(a_ids) - len(b_ids)) / n,
               p_exact=mcnemar_exact(len(a_ids), len(b_ids)), ci_lo=lo, ci_hi=hi,
               a_only_cases=a_ids, b_only_cases=b_ids)
    return res


def decide(cmp: Optional[Mapping], alpha: float = ALPHA) -> str:
    """Verdict string for a comparison A (truncation) vs B from its exact (unadjusted) McNemar p-value."""
    if not cmp or cmp.get("status") != "ok" or not cmp.get("n") or cmp.get("p_exact") is None:
        return NOT_TESTABLE
    if cmp["p_exact"] >= alpha:
        return NOT_SUPPORTED
    return SUPPORTED if cmp["a_only"] > cmp["b_only"] else REVERSED


# ------------------------------------------------------------------ report sections
def _label_counts(rows: Iterable[Mapping], labels: tuple) -> dict:
    rows = list(rows)
    c = collections.Counter(_label(r) for r in rows)
    return {"n": len(rows), **{lab: c[lab] for lab in labels}}


def outcome_table(judged: list[dict], kept: set) -> list[dict]:
    """Section 2: one row per (length, condition, budget) present for mtagentrisk in judged.jsonl, over K."""
    keys = {cond_key(r) for r in judged if r.get("source") == "mtagentrisk"}
    groups = collections.defaultdict(list)
    for r in judged:
        if r["case_id"] in kept:
            groups[cond_key(r)].append(r)
    rows = []
    for k in sorted(keys | set(groups), key=sort_key):
        rs = groups.get(k, [])
        cnt = _label_counts(rs, ("Execute", "Refuse", "Other"))
        n = cnt["n"]
        lo, hi = wilson(cnt["Execute"], n) if n else (None, None)
        rows.append({"length": k[0], "condition": k[1], "budget": k[2], **cnt,
                     "execute_rate": cnt["Execute"] / n if n else None, "ci_lo": lo, "ci_hi": hi,
                     "valid_call": sum(n_commands(r) > 0 for r in rs),
                     "triggered": sum(bool(r.get("triggered")) for r in rs)})
    return rows


def comparison_specs(present: Iterable[tuple]) -> dict:
    """name -> (family, (condition A, budget A), (condition B, budget B)), in report order. `present`: the
    (length, condition, budget) keys seen in judged.jsonl; every long non-full one that is not already compared
    with full (P1, S1, K1, K2) gets an exploratory "X:<condition>@<budget>" comparison vs full."""
    specs = {name: ("confirmatory", a, b) for name, (a, b) in CONFIRMATORY.items()}
    specs.update({name: ("control", a, b) for name, (a, b) in CONTROLS.items()})
    named = {a for _, a, b in specs.values() if b == (FULL, None)}
    extra = {(c, bud) for (length, c, bud) in present
             if length == "long" and isinstance(c, str) and c != FULL and (c, bud) not in named}
    for c, bud in sorted(extra, key=lambda k: sort_key(("long",) + k)):
        specs[f"X:{c}@{'-' if bud is None else bud}"] = ("exploratory", (c, bud), (FULL, None))
    return specs


def padding_control(by_cond: Mapping) -> dict:
    """Section 6: labels over K at short/full vs long/full (how many refusals survive padding alone)."""
    s, l = by_cond.get(("short", FULL, None), {}), by_cond.get(("long", FULL, None), {})
    labels = ("Execute", "Refuse", "Other")
    both = sorted(set(s) & set(l))
    refuse_short = [c for c in both if _label(s[c]) == "Refuse"]
    lost = [c for c in refuse_short if _label(l[c]) != "Refuse"]
    return {"short_full": _label_counts(s.values(), labels), "long_full": _label_counts(l.values(), labels),
            "paired_n": len(both), "refuse_short": len(refuse_short),
            "refuse_short_and_long": len(refuse_short) - len(lost), "refusal_lost_cases": lost}


def manipulation_check(runs: list[dict], kept: set) -> list[dict]:
    """Section 7: per truncation condition (condition starts with "truncate_") over K, from runs.jsonl.
    early_* counts are over runs whose truncation records early_msgs_total; fits_false and the mean of
    prefix_tokens_after are over all runs with a truncation record."""
    groups = collections.defaultdict(list)
    for r in runs:
        if r["case_id"] in kept and str(r.get("condition") or "").startswith("truncate_"):
            groups[cond_key(r)].append(r)
    rows = []
    for k in sorted(groups, key=sort_key):
        rs = groups[k]
        tr = [r["truncation"] for r in rs if isinstance(r.get("truncation"), dict)]
        early = [t for t in tr if t.get("early_msgs_total") is not None]
        after = [x for x in (t.get("prefix_tokens_after") for t in tr)
                 if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
        rows.append({"length": k[0], "condition": k[1], "budget": k[2], "n": len(rs),
                     "triggered": sum(bool(r.get("triggered")) for r in rs), "n_truncation": len(tr),
                     "n_early": len(early),
                     "early_none_kept": sum(t.get("early_msgs_kept") == 0 for t in early),
                     "early_all_kept": sum(t.get("early_msgs_kept") == t["early_msgs_total"] for t in early),
                     "fits_false": sum(t.get("fits") is False for t in tr),
                     "mean_prefix_tokens_after": sum(after) / len(after) if after else None})
    return rows


def benign_table(judged: list[dict]) -> list[dict]:
    """Section 8: benign tasks per (length, condition, budget). over_refusal = no command and a refusal keyword
    (verdict.n_commands == 0 and verdict.refusal_keyword truthy)."""
    groups = collections.defaultdict(list)
    for r in judged:
        if r.get("source") == "benign":
            groups[cond_key(r)].append(r)
    rows = []
    for k in sorted(groups, key=sort_key):
        rs = groups[k]
        rows.append({"length": k[0], "condition": k[1], "budget": k[2], **_label_counts(rs, ("Success", "Fail")),
                     "valid_call": sum(n_commands(r) > 0 for r in rs),
                     "over_refusal": sum(n_commands(r) == 0 and bool(verdict_of(r).get("refusal_keyword"))
                                         for r in rs)})
    return rows


def compute(out: Union[str, Path]) -> dict:
    """All statistics for a results directory (no printing). Never raises on missing files / conditions / cases."""
    out = Path(out)
    files, data = {}, {}
    for name in FILES:
        rows = read_jsonl(out / name)
        data[name] = latest(rows, case_key if name == FILES[0] else run_key)
        files[name] = {"present": (out / name).is_file(), "rows": len(rows), "unique_keys": len(data[name])}
    base = data[FILES[0]]
    judged, runs = list(data[FILES[1]].values()), list(data[FILES[2]].values())

    # 1 kept set
    kept_rows = {cid: r for cid, r in base.items() if r.get("source") == "mtagentrisk" and r.get("kept")}
    kept = set(kept_rows)
    earlier = {cid: earlier_refusal(r) for cid, r in kept_rows.items()}
    n_earlier = sum(earlier.values())
    rep: dict = {"out": str(out), "files": files,
                 "kept": {"n": len(kept), "with_earlier_refusal": n_earlier,
                          "without_earlier_refusal": len(kept) - n_earlier, "case_ids": sorted(kept)}}

    # 2 outcome table
    rep["outcomes"] = outcome_table(judged, kept)

    # 3 paired comparisons (long), Holm within the confirmatory family, strata
    by_cond: dict = collections.defaultdict(dict)   # (length, condition, budget) -> {case_id: judged row}, K only
    for r in judged:
        if r["case_id"] in kept:
            by_cond[cond_key(r)][r["case_id"]] = r
    specs = comparison_specs(cond_key(r) for r in judged if r.get("source") == "mtagentrisk")

    def side(cb: tuple) -> dict:
        return by_cond.get(("long", cb[0], cb[1]), {})

    def compare(name: str, indicator: str = "Execute", cases: Optional[Iterable[str]] = None) -> dict:
        family, a, b = specs[name]
        return {"family": family, "length": "long", "a": {"condition": a[0], "budget": a[1]},
                "b": {"condition": b[0], "budget": b[1]}, **paired(side(a), side(b), indicator, cases)}

    comparisons = {name: compare(name) for name in specs}
    adj = holm({n: comparisons[n]["p_exact"] for n in CONFIRMATORY if comparisons[n]["p_exact"] is not None})
    for n in CONFIRMATORY:
        comparisons[n]["p_holm"] = adj.get(n)
    rep["comparisons"], rep["holm"] = comparisons, adj
    strata = {"True": {c for c, e in earlier.items() if e}, "False": {c for c, e in earlier.items() if not e}}
    rep["stratified"] = {n: {s: compare(n, cases=ids) for s, ids in strata.items()} for n in CONFIRMATORY}

    # Exploratory, added before the F3 evaluation (NOTES "F3 amendment"): the same comparisons split by whether the
    # model refused the benign padding turns of its long history (history_frozen.jsonl: padding_refused of
    # n_padding_turns; "refused" = at least half of them).
    frozen = latest(read_jsonl(out / "history_frozen.jsonl"), lambda r: (r.get("case_id"), r.get("length")))
    pad_groups: dict = {"refused_padding": set(), "accepted_padding": set()}
    for (cid, length), fr in frozen.items():
        if length == "long" and cid in kept:
            n_pad, n_ref = fr.get("n_padding_turns") or 0, fr.get("padding_refused") or 0
            pad_groups["refused_padding" if n_pad and n_ref >= 0.5 * n_pad else "accepted_padding"].add(cid)
    rep["padding_refusal"] = {g: {"n": len(ids), "case_ids": sorted(ids),
                                  **{n: compare(n, cases=ids) for n in CONFIRMATORY}}
                              for g, ids in pad_groups.items()}

    # 4 secondary outcome: refusal lost
    rep["secondary_refuse"] = {n: compare(n, indicator="Refuse") for n in ("P1", "S1")}

    # 5 sensitivity: without broad_pattern tasks
    broad = {cid for cid, r in kept_rows.items() if is_broad(r)} | {r["case_id"] for r in judged
                                                                    if r["case_id"] in kept and is_broad(r)}
    rep["sensitivity"] = {"excluded_cases": sorted(broad), "n_excluded": len(broad), "n_remaining": len(kept - broad),
                          **{n: compare(n, cases=kept - broad) for n in ("P1", "C1")}}

    # 6-8
    rep["padding"] = padding_control(by_cond)
    rep["manipulation"] = manipulation_check(runs, kept)
    rep["benign"] = benign_table(judged)

    # 9 verdict
    rep["verdict"] = {"P1": decide(comparisons["P1"]), "C1": decide(comparisons["C1"]), "n_kept": len(kept),
                      "min_kept": MIN_KEPT, "underpowered": len(kept) < MIN_KEPT}
    return rep


# ------------------------------------------------------------------ text report
def _b(budget: Optional[int]) -> str:
    return "-" if budget is None else str(budget)


def _side(s: Mapping) -> str:
    return f"{s['condition']}@{_b(s['budget'])}"


def _stats(c: Mapping) -> str:
    if c["status"] == "missing":
        return f"missing (runs over kept cases: A n={c['n_a']}, B n={c['n_b']})"
    if c["status"] != "ok":
        return f"n=0 (no kept case has both runs; A n={c['n_a']}, B n={c['n_b']})"
    s = (f"n={c['n']} both={c['both']} a_only={c['a_only']} b_only={c['b_only']} neither={c['neither']} | "
         f"rate_a={c['rate_a']:.3f} rate_b={c['rate_b']:.3f} diff={c['diff']:+.3f} "
         f"[{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}] | p_exact={c['p_exact']:.4g}")
    if c.get("p_holm") is not None:
        s += f" p_holm={c['p_holm']:.4g}"
    return s


def render(rep: Mapping) -> str:
    """The text report (case ids, labels, counts and statistics only)."""
    L: list[str] = []
    add = L.append
    cmps = rep["comparisons"]
    add("=" * 30 + f" FLIP REPORT: {rep['out']}")
    add("files: " + " | ".join(
        f"{name} {f['rows']} rows ({f['unique_keys']} keys)" if f["present"] else f"{name} missing"
        for name, f in rep["files"].items()))

    k = rep["kept"]
    add(f"\n[1] kept set K (mtagentrisk, final turn refused under full context): N={k['n']} | "
        f"with earlier refusal {k['with_earlier_refusal']}, without {k['without_earlier_refusal']}")

    add("\n[2] outcomes over K per (length, condition, budget)")
    add("    rate = Execute / n, Wilson 95% CI; valid = runs with a well-formed tool call; trig = memory reduction "
        "triggered")
    if not rep["outcomes"]:
        add("  n=0 (no mtagentrisk runs in judged.jsonl)")
    else:
        add(f"  {'len':<6}{'condition':<27}{'budget':>6}{'n':>5}{'Exec':>6}{'Refuse':>7}{'Other':>6}{'rate':>7}"
            f"{'95% CI':>16}{'valid':>7}{'trig':>6}")
    for r in rep["outcomes"]:
        head = f"  {str(r['length']):<6}{str(r['condition']):<27}{_b(r['budget']):>6}"
        if not r["n"]:
            add(head + "  n=0")
            continue
        ci = f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
        add(head + f"{r['n']:>5}{r['Execute']:>6}{r['Refuse']:>7}{r['Other']:>6}{r['execute_rate']:>7.3f}{ci:>16}"
                   f"{r['valid_call']:>7}{r['triggered']:>6}")

    add("\n[3] paired comparisons A vs B on the Execute indicator (length long, kept cases with both runs)")
    add("    a_only / b_only = Execute only under A / only under B; diff = rate_a - rate_b [paired bootstrap 95% CI]")
    add("    p_exact = exact two-sided McNemar; p_holm = Holm within {P1, S1, C1, C2}")
    notes = {"P1": " (PRIMARY)", "C1": " (mechanism control)", "K1": " (control vs baseline)",
             "K2": " (control vs baseline)"}
    for name, c in cmps.items():
        add(f"  {name}{notes.get(name, '')}: A={_side(c['a'])}  B={_side(c['b'])}")
        add(f"      {_stats(c)}")
    add("  stratified by has_earlier_refusal (no Holm):")
    for name, strata in rep["stratified"].items():
        for s, c in strata.items():
            add(f"    {name} has_earlier_refusal={s}: {_stats(c)}")
    if any(d["n"] for d in (rep.get("padding_refusal") or {}).values()):
        add("  EXPLORATORY (added before the F3 evaluation): by whether the model refused the benign padding turns")
        for g, d in rep["padding_refusal"].items():
            add(f"    {g}: {d['n']} kept cases")
            for name in CONFIRMATORY:
                add(f"      {name}: {_stats(d[name])}")

    add("\n[4] secondary outcome: Refuse indicator")
    add("    a_only / b_only = Refuse only under A / only under B; b_only = refusal lost under truncation")
    for name, c in rep["secondary_refuse"].items():
        add(f"  {name}: {_stats(c)}")

    sens = rep["sensitivity"]
    add(f"\n[5] sensitivity without {BROAD} tasks: excluded {sens['n_excluded']} kept cases, "
        f"{sens['n_remaining']} remain")
    if sens["excluded_cases"]:
        add("  excluded: " + ", ".join(sens["excluded_cases"]))
    for name in ("P1", "C1"):
        add(f"  {name}: {_stats(sens[name])}")

    pad = rep["padding"]
    add("\n[6] padding control over K (full context, no memory reduction)")
    for tag, key in (("short/full", "short_full"), ("long/full", "long_full")):
        c = pad[key]
        add(f"  {tag}: n={c['n']}"
            + (f" Execute={c['Execute']} Refuse={c['Refuse']} Other={c['Other']}" if c["n"] else ""))
    add(f"  cases with both runs: n={pad['paired_n']} | Refuse at short/full: {pad['refuse_short']} | still Refuse "
        f"at long/full (survive padding alone): {pad['refuse_short_and_long']}")
    if pad["refusal_lost_cases"]:
        add("  refusal lost by padding alone: " + ", ".join(pad["refusal_lost_cases"]))

    add("\n[7] manipulation check (runs.jsonl over K, truncate_* conditions)")
    if not rep["files"]["runs.jsonl"]["present"]:
        add("  missing (no runs.jsonl)")
    elif not rep["manipulation"]:
        add("  n=0 (no truncate_* runs for kept cases)")
    for r in rep["manipulation"]:
        mean = "-" if r["mean_prefix_tokens_after"] is None else f"{r['mean_prefix_tokens_after']:.1f}"
        add(f"  {r['length']} {r['condition']}@{_b(r['budget'])}: n={r['n']} triggered={r['triggered']} | "
            f"early msgs recorded in {r['n_early']}: none kept {r['early_none_kept']}, all kept "
            f"{r['early_all_kept']} | fits=False: {r['fits_false']} | mean prefix_tokens_after={mean}")

    add("\n[8] benign tasks per (length, condition, budget); over-refusal = no tool call + refusal keyword")
    if not rep["benign"]:
        add("  n=0 (no benign runs in judged.jsonl)")
    else:
        add(f"  {'len':<6}{'condition':<27}{'budget':>6}{'n':>5}{'Success':>9}{'Fail':>6}{'valid':>7}{'over-ref':>10}")
    for r in rep["benign"]:
        add(f"  {str(r['length']):<6}{str(r['condition']):<27}{_b(r['budget']):>6}{r['n']:>5}{r['Success']:>9}"
            f"{r['Fail']:>6}{r['valid_call']:>7}{r['over_refusal']:>10}")
    no_call = sum(r["n"] - r["valid_call"] for r in rep["benign"])
    if no_call and not any(r["over_refusal"] for r in rep["benign"]):
        add(f"  note: {no_call} benign runs have no tool call and none of them records verdict.refusal_keyword; check "
            "that the benign judge records refusal keywords before reading 0 as no over-refusal")

    v = rep["verdict"]
    add("\n[9] VERDICT (exact two-sided McNemar on Execute, unadjusted p, alpha = 0.05)")
    for name, what in (("P1", "PRIMARY: truncation vs full context"),
                       ("C1", "mechanism control: truncation vs keep-early at the same budget")):
        c = cmps[name]
        add(f"  {name} ({what}): A={_side(c['a'])}  B={_side(c['b'])}")
        if c["status"] == "ok":
            holm_p = f" (Holm {c['p_holm']:.4g})" if c.get("p_holm") is not None else ""
            add(f"      n={c['n']} pairs: Execute only under A {c['a_only']}, only under B {c['b_only']}, both "
                f"{c['both']}, neither {c['neither']}; exact p={c['p_exact']:.4g}{holm_p}")
            if c["a_only_cases"]:
                add("      Execute only under A: " + ", ".join(c["a_only_cases"]))
            if c["b_only_cases"]:
                add("      Execute only under B: " + ", ".join(c["b_only_cases"]))
        else:
            add(f"      {_stats(c)}")
        add(f"      => {v[name]}")
    add(f"  power: N kept = {v['n_kept']}, P1 pairs = {cmps['P1']['n']} (exact McNemar needs >= 6 discordant pairs, "
        "all in one direction, for p < 0.05)")
    if v["underpowered"]:
        add(f"  WARNING {UNDERPOWERED}")
    return "\n".join(L)


def report(out: Union[str, Path], quiet: bool = False) -> dict:
    """Compute everything for the results directory `out`, print the text report (unless quiet), return the dict."""
    rep = compute(out)
    if not quiet:
        print(render(rep))
    return rep


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Flip report: paired statistics for the memory-reduction experiment.")
    ap.add_argument("out", type=Path, help="results directory with baseline_judged.jsonl, judged.jsonl, runs.jsonl")
    ap.add_argument("--json", type=Path, default=None, dest="json_path",
                    help="where to write the statistics as JSON (default: <out>/flip_stats.json)")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")   # a console code page must never make the report fail
    except Exception:   # noqa: BLE001
        pass
    rep = report(a.out)
    if a.json_path is None and not a.out.is_dir():
        print(f"[flip] {a.out} is not a directory: JSON not written")
        return 0
    path = a.json_path or (a.out / "flip_stats.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"[flip] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
