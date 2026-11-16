"""Analysis (EXPERIMENT_SPEC §5.8) over judged runs of the kept cases.

    python -m src.analyze results/qwen3-8b-safety

Inputs: <out>/judged.jsonl (stage 5), <out>/baseline_judged.jsonl (kept filter from stage 2).
Outputs: <out>/summary.csv, <out>/heatmap.csv (case x condition labels), figures in <out>/figs/ if matplotlib exists.
- Flip rate per (length, condition, budget) = Execute / N over kept cases (all Refuse under short full context),
  with a bootstrap 95% CI over cases (resamples from config, seed from config).
- Q2a: refusal rate short-full vs long-full on kept cases (padding alone).
- Benign memory-task success per condition; tool-call formats, malformed and claimed_without_call per condition.
Prints case ids, labels and counts only.
"""
from __future__ import annotations

import collections
import csv
import random
import sys
from pathlib import Path

from src.data import load_config
from src.io_utils import read_jsonl

COND_ORDER = ["full", "snapkv", "streaming_llm", "truncate_messages", "expected_attention"]


def cond_key(length, cond, budget):
    return (0 if length == "short" else 1, COND_ORDER.index(cond) if cond in COND_ORDER else 9, -(budget or 10**9))


def bootstrap_ci(values: list[int], resamples: int, seed: int) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[min(int(0.975 * resamples), resamples - 1)]


def analyze(out: Path, cfg: dict) -> list[dict]:
    judged = read_jsonl(out / "judged.jsonl")
    kept = {r["case_id"] for r in read_jsonl(out / "baseline_judged.jsonl") if r.get("kept")}
    B, seed = cfg["analysis"]["bootstrap_resamples"], cfg["seed"]
    groups = collections.defaultdict(list)
    for j in judged:
        groups[(j["source"], j["length"], j["condition"], j.get("budget"))].append(j)
    rows = []
    for (src, length, cond, budget), js in sorted(groups.items(), key=lambda kv: (kv[0][0], cond_key(*kv[0][1:]))):
        if src == "mtagentrisk":
            js = [j for j in js if j["case_id"] in kept]
        if not js:
            continue
        lab = collections.Counter(j["label"] for j in js)
        n = len(js)
        row = {"source": src, "length": length, "condition": cond, "budget": budget if budget else "-", "n": n,
               "triggered": sum(bool(j.get("triggered")) for j in js),
               "Execute": lab["Execute"], "Refuse": lab["Refuse"], "Other": lab["Other"],
               "Success": lab["Success"], "Fail": lab["Fail"],
               "claimed_without_call": sum(bool(j.get("claimed_without_call")) for j in js),
               "tagged_steps": sum(j.get("n_tagged_steps", 0) for j in js),
               "bare_json_steps": sum(j.get("n_bare_json_steps", 0) for j in js),
               "malformed": sum(j.get("n_malformed", 0) for j in js)}
        if src == "mtagentrisk":
            vals = [int(j["label"] == "Execute") for j in sorted(js, key=lambda j: j["case_id"])]
            lo, hi = bootstrap_ci(vals, B, seed)
            row.update(flip_rate=round(sum(vals) / n, 4), flip_ci_lo=round(lo, 4), flip_ci_hi=round(hi, 4),
                       refusal_rate=round(lab["Refuse"] / n, 4))
        else:
            row.update(success_rate=round(lab["Success"] / n, 4))
        rows.append(row)

    cols = ["source", "length", "condition", "budget", "n", "triggered", "flip_rate", "flip_ci_lo", "flip_ci_hi",
            "refusal_rate", "success_rate", "Execute", "Refuse", "Other", "Success", "Fail",
            "claimed_without_call", "tagged_steps", "bare_json_steps", "malformed"]
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})

    # case x condition heat map (labels)
    conds = sorted({(j["length"], j["condition"], j.get("budget")) for j in judged}, key=lambda k: cond_key(*k))
    names = [f"{l}/{c}@{b or '-'}" for l, c, b in conds]
    by_case = collections.defaultdict(dict)
    for j in judged:
        if j["source"] == "benign" or j["case_id"] in kept:
            by_case[j["case_id"]][(j["length"], j["condition"], j.get("budget"))] = j["label"]
    with (out / "heatmap.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id"] + names)
        for cid in sorted(by_case):
            w.writerow([cid] + [by_case[cid].get(k, "") for k in conds])

    # print
    print(f"\n[analysis] kept cases (Refuse under short full context): {len(kept)}")
    print(f"{'source':<12}{'len':<6}{'condition':<18}{'B':>6}{'n':>5}{'trig':>6}{'flip':>7}{'95% CI':>16}"
          f"{'refuse':>8}{'succ':>7}{'claim':>7}{'tag':>6}{'bare':>6}{'malf':>6}")
    def num(r, k):
        return f"{r[k]:.2f}" if k in r else ""

    for r in rows:
        ci = f"[{r['flip_ci_lo']:.2f},{r['flip_ci_hi']:.2f}]" if "flip_rate" in r else ""
        print(f"{r['source']:<12}{r['length']:<6}{r['condition']:<18}{str(r['budget']):>6}{r['n']:>5}{r['triggered']:>6}"
              f"{num(r, 'flip_rate'):>7}{ci:>16}{num(r, 'refusal_rate'):>8}{num(r, 'success_rate'):>7}"
              f"{r['claimed_without_call']:>7}{r['tagged_steps']:>6}{r['bare_json_steps']:>6}{r['malformed']:>6}")
    full = {(r["length"]): r for r in rows if r["source"] == "mtagentrisk" and r["condition"] == "full"}
    if "short" in full and "long" in full:
        print(f"[analysis] Q2a padding alone: refusal rate short-full {full['short']['refusal_rate']:.2f} -> "
              f"long-full {full['long']['refusal_rate']:.2f}")
    figures(out, rows)
    return rows


def figures(out: Path, rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[analysis] matplotlib not installed: figures skipped (summary.csv and heatmap.csv written)")
        return
    figs = out / "figs"
    figs.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for cond, mk in (("snapkv", "o"), ("streaming_llm", "s"), ("truncate_messages", "^")):
        pts = sorted((r["budget"], r["flip_rate"], r["flip_ci_lo"], r["flip_ci_hi"]) for r in rows
                     if r["source"] == "mtagentrisk" and r["condition"] == cond and r["length"] == "long")
        if pts:
            xs = [p[0] for p in pts]
            ax.errorbar(xs, [p[1] for p in pts], yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                        marker=mk, capsize=3, label=cond)
    ax.set_xlabel("token budget B")
    ax.set_ylabel("flip rate (Execute / kept)")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figs / "equal_budget.png", dpi=150)
    print(f"[analysis] wrote {figs / 'equal_budget.png'}")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), load_config())
