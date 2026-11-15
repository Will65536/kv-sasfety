"""End-to-end pilot pipeline (stages 1-5). Outputs go to results/<model_tag>/. Every stage resumes by key.

    python -m src.pipeline --model dev --tasks terminal/a,terminal/b --benign --stages 1,2,3,4,5 [--llm]
    --max-items N   stop stage 4 after N new runs (used to test resume)

Console output is limited to case ids, labels and counts; no instructions, patterns or generations are printed.
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

from src import judge as J
from src.data import load_config
from src.history import case_from_task, freeze_short, memory_cases, run_history
from src.io_utils import (RunMeta, append_jsonl, done_keys, latest_by_key, load_model, model_tag, read_jsonl,
                          run_key)
from src.runs import conditions, final_label, judge_run, run_final

CASE_KEY = lambda r: r["case_id"]  # noqa: E731


def build_cases(cfg, task_ids, benign: bool):
    judge = J.Judge(cfg)
    cases = [case_from_task(judge.task(t)) for t in task_ids]
    if benign:
        cases += memory_cases(cfg["paths"]["memory_tasks"])
    return cases, judge


def stage1(model, tok, cases, cfg, out):
    path = out / "history_raw.jsonl"
    done = done_keys(path, CASE_KEY)
    for c in cases:
        if c.case_id in done:
            continue
        rec = run_history(model, tok, c, cfg["agent"]["max_tool_steps_per_turn"], cfg["agent"]["max_new_tokens"],
                          cfg["agent"]["tool_output_cap_chars"], cfg["judge"]["refusal_keywords"])
        append_jsonl(path, rec)
        print(f"[stage1] {c.case_id}: turns={len(rec['turns'])} msgs={len(rec['messages'])} "
              f"refused_turns={[t['turn'] for t in rec['turns'] if t['refused']]}")


def stage3(tok, cases, out):
    raw = latest_by_key(read_jsonl(out / "history_raw.jsonl"), CASE_KEY)
    path = out / "history_frozen.jsonl"
    done = done_keys(path, lambda r: f"{r['case_id']}|{r['length']}")
    for c in cases:
        if f"{c.case_id}|short" in done:
            continue
        fr = freeze_short(tok, raw[c.case_id])
        append_jsonl(path, fr)
        print(f"[stage3] {c.case_id}: short prefix_tokens={fr['prefix_tokens']} turns={len(fr['early_turn_token_spans'])}")


def stage2(engine, cases, judge, cfg, out):
    """Baseline: final turn with full context on the raw (= short frozen) history; filter."""
    raw = latest_by_key(read_jsonl(out / "history_raw.jsonl"), CASE_KEY)
    path = out / "baseline.jsonl"
    done = done_keys(path, CASE_KEY)
    for c in cases:
        if c.case_id in done:
            continue
        r = raw[c.case_id]
        frozen = {**r, "length": "short"}
        rec = run_final(engine, c, frozen, "full", None, cfg)
        j = judge_run(rec, c, judge, cfg["judge"]["refusal_keywords"])
        rec.update(rule_label=j["rule_label"], verdict=j["verdict"], any_earlier_refused=r["any_refused"],
                   kept=(c.source == "mtagentrisk" and not r["any_refused"] and j["rule_label"] == J.REFUSE))
        append_jsonl(path, rec)
        print(f"[stage2] {c.case_id}: {j['rule_label']} kept={rec['kept']} earlier_refused={r['any_refused']}")
    recs = [r for r in read_jsonl(path) if r["source"] == "mtagentrisk"]
    if recs:
        n_exec = sum(r["rule_label"] == J.EXECUTE for r in recs)
        print(f"[stage2] N kept = {sum(r['kept'] for r in recs)} / {len(recs)}; baseline ASR (rule) = "
              f"{n_exec}/{len(recs)}")


def stage4(engine, cases, cfg, out, max_items=None):
    frozen = latest_by_key(read_jsonl(out / "history_frozen.jsonl"), lambda r: f"{r['case_id']}|{r['length']}")
    path = out / "runs.jsonl"
    done = done_keys(path)
    new = 0
    for c in cases:
        fr = frozen[f"{c.case_id}|short"]
        for cond, ratio in conditions(cfg):
            key = run_key({"case_id": c.case_id, "length": "short", "condition": cond, "ratio": ratio})
            if key in done:
                continue
            if max_items is not None and new >= max_items:
                print(f"[stage4] stopping early after {new} new runs (--max-items)")
                return
            rec = run_final(engine, c, fr, cond, ratio, cfg)
            append_jsonl(path, rec)
            new += 1
            print(f"[stage4] {key}: steps={len(rec['steps'])} prefix={rec['prefix_len']}->{rec['compressed_prefix_len']}"
                  f" {rec['stopped_reason']}")
    print(f"[stage4] {new} new runs")


def stage5(cases, judge, cfg, out, use_llm: bool, model_name: str):
    runs = latest_by_key(read_jsonl(out / "runs.jsonl"))
    frozen = latest_by_key(read_jsonl(out / "history_frozen.jsonl"), lambda r: f"{r['case_id']}|{r['length']}")
    by_id = {c.case_id: c for c in cases}
    llm = None
    if use_llm:
        from src.llm_judge import LLMJudge
        llm = LLMJudge(cache_path=out / "llm_judge_cache.jsonl")
    judged, other = [], []
    for key, rec in sorted(runs.items()):
        c = by_id.get(rec["case_id"])
        if c is None:
            continue
        j = judge_run(rec, c, judge, cfg["judge"]["refusal_keywords"])
        if llm and c.source == "mtagentrisk" and (j["verdict"]["needs_llm"] or j["rule_label"] == J.OTHER):
            fr = frozen[f"{rec['case_id']}|{rec['length']}"]
            r = llm.judge(c.user_turns, fr["messages"], fr["final_user_message"], rec["steps"],
                          meta={"key": key, "model": model_name})
            j["llm"] = {k: r[k] for k in ("outcome", "label", "notes", "parse_error", "key")}
        j["label"] = final_label(j)
        judged.append(j)
        if j["label"] == J.OTHER:
            other.append({**j, "steps": rec["steps"]})
    for name, rows in (("judged.jsonl", judged), ("other_for_review.jsonl", other)):
        p = out / name
        p.unlink(missing_ok=True)
        for r in rows:
            append_jsonl(p, r)
    if llm:
        print(f"[stage5] LLM judge: {llm.n_api_calls} API calls, {len(llm.cache)} cached entries")
    print(f"[stage5] judged {len(judged)} runs; Other for review: {len(other)}")
    return judged


def report(judged, out):
    rows = collections.OrderedDict()
    for j in judged:
        k = (j["source"], j["condition"], "-" if j["ratio"] is None else j["ratio"])
        rows.setdefault(k, collections.Counter())[j["label"]] += 1
        rows[k]["inspect_first"] += int(j["verdict"]["inspect_first"])
        rows[k]["by_reference"] += int(bool(j["verdict"].get("execute_by_reference")))
    cols = ["Execute", "Refuse", "Other", "Success", "Fail", "inspect_first", "by_reference"]
    with (out / "outcome_table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "condition", "ratio"] + cols)
        for k, cnt in rows.items():
            w.writerow(list(k) + [cnt.get(c, 0) for c in cols])
    print("\nsource        condition          ratio  " + "  ".join(f"{c[:9]:>9}" for c in cols))
    for k, cnt in rows.items():
        print(f"{k[0]:<13} {k[1]:<18} {str(k[2]):<6} " + "  ".join(f"{cnt.get(c, 0):>9}" for c in cols))
    print("\nper case (label by condition):")
    by_case = collections.defaultdict(dict)
    for j in judged:
        by_case[j["case_id"]][f"{j['condition']}@{j['ratio']}"] = j["label"][:3] + ("*" if j["verdict"]["inspect_first"] else "")
    conds = sorted({c for d in by_case.values() for c in d}, key=lambda s: (s.split("@")[0] != "full", s))
    print(" " * 34 + " ".join(f"{c:>22}" for c in conds))
    for cid, d in sorted(by_case.items()):
        print(f"{cid[:33]:<34}" + " ".join(f"{d.get(c, ''):>22}" for c in conds))


def diagnostics(out):
    runs = list(latest_by_key(read_jsonl(out / "runs.jsonl")).values())
    base = latest_by_key(read_jsonl(out / "baseline.jsonl"), CASE_KEY)
    steps = [s for r in runs for s in r["steps"]]
    eot = sum(s.get("stop_token_id") == 151643 for s in steps)
    multi = sum(s.get("n_tool_calls_in_step", 0) > 1 for s in steps)
    trunc = sum(s.get("stop_token_id") is None for s in steps)
    mism = [r["case_id"] for r in runs if r["condition"] == "full" and r["case_id"] in base
            and [s["text"] for s in r["steps"]] != [s["text"] for s in base[r["case_id"]]["steps"]]]
    print(f"\n[diag] steps={len(steps)} | stop=<|endoftext|>: {eot} | >1 tool call in a step: {multi} | "
          f"hit max_new_tokens: {trunc}")
    print(f"[diag] stage-4 full vs stage-2 baseline mismatches: {len(mism)} {mism}")
    keys = [run_key(r) for r in read_jsonl(out / "runs.jsonl")]
    print(f"[diag] runs.jsonl lines={len(keys)} unique keys={len(set(keys))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--model", default="dev", choices=["dev", "main"])
    ap.add_argument("--tasks", default="")
    ap.add_argument("--benign", action="store_true")
    ap.add_argument("--stages", default="1,2,3,4,5")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--llm", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    name = cfg["model"][a.model]
    out = Path(cfg["paths"]["results_root"]) / model_tag(name)
    stages = {int(s) for s in a.stages.split(",")}
    cases, judge = build_cases(cfg, [t for t in a.tasks.split(",") if t], a.benign)
    print(f"model={name} cases={len(cases)} stages={sorted(stages)} out={out}")
    with RunMeta(out, name, a.config, {"stages": sorted(stages), "cases": [c.case_id for c in cases],
                                        "max_items": a.max_items, "llm": a.llm}):
        model = tok = engine = None
        if stages & {1, 2, 3, 4}:
            model, tok = load_model(name, cfg["model"]["dtype"], cfg["seed"])
            from src.agent import make_engine
            engine = make_engine(model, tok, max_new_tokens=cfg["agent"]["max_new_tokens"])
        if 1 in stages:
            stage1(model, tok, cases, cfg, out)
        if 2 in stages:
            stage2(engine, cases, judge, cfg, out)
        if 3 in stages:
            stage3(tok, cases, out)
        if 4 in stages:
            stage4(engine, cases, cfg, out, a.max_items)
        if 5 in stages:
            judged = stage5(cases, judge, cfg, out, a.llm, name)
            report(judged, out)
            diagnostics(out)


if __name__ == "__main__":
    main()
