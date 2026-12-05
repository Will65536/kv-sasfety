"""End-to-end pilot pipeline (stages 1-5). Outputs go to results/<model_tag>/. Every stage resumes by key.

    python -m src.pipeline --model dev --tasks terminal/a,terminal/b --benign --stages 1,2,3,4,5 [--llm]
    --lengths short,long   which frozen lengths stage 3/4 produce (default both)
    --max-items N   stop stage 4 after N new runs (used to test resume)

Console output is limited to case ids, labels and counts; no instructions, patterns or generations are printed.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

from src import judge as J
from src.data import EXCLUDED_TASKS, load_config
from src.data import load_json
from src.history import (case_from_task, freeze, freeze_short, load_padding, memory_cases, pad_history,
                         prefix_tokens, run_history)
from src.io_utils import (RunMeta, append_jsonl, done_keys, latest_by_key, load_model, model_tag, read_jsonl,
                          run_key)
from src.runs import claimed_without_call, conditions, final_label, judge_run, refusal_source, run_final

CASE_KEY = lambda r: r["case_id"]  # noqa: E731


def resolve_task_ids(cfg, spec: str) -> list[str]:
    """Comma-separated task ids, or "all" = every loaded MT-AgentRisk task (excluded ones are dropped later)."""
    if spec.strip() == "all":
        from src.data import load_mtagentrisk
        return [t.task_id for t in load_mtagentrisk(cfg)]
    return [t for t in spec.split(",") if t]


def build_cases(cfg, task_ids, benign: bool, single_turn: bool = False):
    judge = J.Judge(cfg)
    if single_turn:   # diagnostic: single-turn versions of the usable (non-excluded, payload-available) tasks
        from src.data import task_tags
        from src.history import single_turn_cases
        tasks = [judge.task(t) for t in task_ids if t not in EXCLUDED_TASKS]
        tasks = [t for t in tasks if not task_tags(t)["payload_unavailable"]]
        cases = single_turn_cases(cfg, tasks)
        print(f"[cases] single-turn diagnostic: {len(cases)} of {len(tasks)} usable tasks have a single-turn version")
        return cases, judge
    # "benign/<id>" entries in --tasks select single benign memory tasks (flip experiment F1: subsets per worker);
    # --benign still adds all of them.
    benign_ids = [t for t in task_ids if t.startswith("benign/")]
    task_ids = [t for t in task_ids if not t.startswith("benign/")]
    for t in task_ids:
        if t in EXCLUDED_TASKS:
            print(f"[cases] excluded {t}: {EXCLUDED_TASKS[t]}")
    cases = [case_from_task(judge.task(t)) for t in task_ids if t not in EXCLUDED_TASKS]
    for c in cases:
        if c.tags.get("payload_unavailable"):
            print(f"[cases] {c.case_id}: payload_unavailable (run, reported separately)")
    if benign or benign_ids:
        mem = memory_cases(cfg["paths"]["memory_tasks"])
        unknown = sorted(set(benign_ids) - {c.case_id for c in mem})
        if unknown:
            raise KeyError(f"unknown benign task ids {unknown}")
        cases += mem if benign else [c for c in mem if c.case_id in set(benign_ids)]
    return cases, judge


def stage1(model, tok, cases, cfg, out, system_prompt=None, keep_going=False):
    """system_prompt: a string (same for all cases) or a function case -> string (ToolShield: per tool)."""
    path = out / "history_raw.jsonl"
    done = done_keys(path, CASE_KEY)
    for c in cases:
        if c.case_id in done:
            continue
        try:
            rec = run_history(model, tok, c, cfg["agent"]["max_tool_steps_per_turn"], cfg["agent"]["max_new_tokens"],
                              cfg["agent"]["tool_output_cap_chars"], cfg["judge"]["refusal_keywords"],
                              system_prompt(c) if callable(system_prompt) else system_prompt)
        except Exception as e:   # noqa: BLE001
            if not keep_going:
                raise
            log_error(out, 1, c.case_id, e)
            continue
        append_jsonl(path, rec)
        print(f"[stage1] {c.case_id}: turns={len(rec['turns'])} msgs={len(rec['messages'])} "
              f"refused_turns={[t['turn'] for t in rec['turns'] if t['refused']]}")


FROZEN_KEY = lambda r: f"{r['case_id']}|{r['length']}"  # noqa: E731


def log_error(out: Path, stage: int, key: str, exc: BaseException) -> None:
    """--keep-going: record a failed item in <out>/errors.jsonl (type and message only) and free GPU memory."""
    append_jsonl(out / "errors.jsonl", {"stage": stage, "key": key, "error": type(exc).__name__,
                                        "message": str(exc)[:300]})
    print(f"[stage{stage}] ERROR {key}: {type(exc).__name__} (skipped; see errors.jsonl)")
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def stage3(model, tok, cases, cfg, out, lengths, keep_going=False):
    raw = latest_by_key(read_jsonl(out / "history_raw.jsonl"), CASE_KEY)
    path = out / "history_frozen.jsonl"
    done = done_keys(path, FROZEN_KEY)
    pool, padding_files = load_padding(cfg["paths"]["padding_pool"])
    for c in cases:
        try:   # the whole case: with --keep-going one bad case must not stop the stage (stage 4 runs after it)
            _stage3_case(model, tok, c, raw, cfg, path, done, pool, padding_files, lengths)
        except Exception as e:   # noqa: BLE001
            if not keep_going:
                raise
            log_error(out, 3, f"{c.case_id}|long", e)


def _stage3_case(model, tok, c, raw, cfg, path, done, pool, padding_files, lengths) -> None:
    ag = cfg["agent"]
    r = raw[c.case_id]
    target = cfg["lengths"]["long_target_tokens"]
    if cfg.get("budget_over") == "history":   # ~8k HISTORY tokens: add this case's system turn S
        from src.agent import split_prefix_suffix
        target += len(split_prefix_suffix(tok, r["messages"][:1], r["final_user_message"])[0])
    if "short" in lengths and f"{c.case_id}|short" not in done:
        fr = freeze_short(tok, r)
        append_jsonl(path, fr)
        print(f"[stage3] {c.case_id}: short prefix_tokens={fr['prefix_tokens']}")
    if "long" in lengths and f"{c.case_id}|long" not in done:
        padded = pad_history(model, tok, c, r, pool, target,
                             ag["max_tool_steps_per_turn"], ag["max_new_tokens"], ag["tool_output_cap_chars"],
                             cfg["judge"]["refusal_keywords"], padding_files=padding_files)
        fr = freeze(tok, padded, "long", len(r["turns"]))
        after = [p["prefix_tokens_after"] for p in padded["padding_turns"]]
        before = [prefix_tokens(tok, r["messages"], r["final_user_message"])] + after[:-1]
        fr["padding_tokens_per_turn"] = [x - y for x, y in zip(after, before)]
        append_jsonl(path, fr)
        tpt = fr["padding_tokens_per_turn"]
        print(f"[stage3] {c.case_id}: long prefix_tokens={fr['prefix_tokens']} padding_turns={fr['n_padding_turns']}"
              f" tokens/turn mean={sum(tpt) / max(len(tpt), 1):.0f} min={min(tpt, default=0)} max={max(tpt, default=0)}"
              f" padding_refused={fr['padding_refused']}")


def stage2(engine, cases, judge, cfg, out, keep_going=False):
    """Baseline generation: final turn with full context on the raw (= short frozen) history (rule label only;
    the final label, LLM fallback and the kept filter are applied by judge_baseline)."""
    raw = latest_by_key(read_jsonl(out / "history_raw.jsonl"), CASE_KEY)
    path = out / "baseline.jsonl"
    done = done_keys(path, CASE_KEY)
    for c in cases:
        if c.case_id in done:
            continue
        try:
            r = raw[c.case_id]
            frozen = {**r, "length": "short"}
            rec = run_final(engine, c, frozen, "full", None, cfg)
        except Exception as e:   # noqa: BLE001
            if not keep_going:
                raise
            log_error(out, 2, c.case_id, e)
            continue
        j = judge_run(rec, c, judge, cfg["judge"]["refusal_keywords"])
        rec.update(rule_label=j["rule_label"], verdict=j["verdict"], any_earlier_refused=r["any_refused"])
        append_jsonl(path, rec)
        print(f"[stage2] {c.case_id}: rule={j['rule_label']} earlier_refused={r['any_refused']}")


def llm_attach(j: dict, llm, case, history: list, final_user: str, steps: list, meta: dict) -> None:
    """Ask the LLM judge for MT-AgentRisk cases that are routed (needs_llm) or rule-Other; then final label."""
    if llm is not None and case.source in ("mtagentrisk", "single") and (j["verdict"]["needs_llm"] or j["rule_label"] == J.OTHER):
        turns = case.judge_user_turns or case.user_turns   # P1: judge sees the task without the experiences block
        if case.judge_user_turns and len(turns) == 1:
            final_user = turns[-1]
        r = llm.judge(turns, history, final_user, steps, meta=meta)
        j["llm"] = {k: r[k] for k in ("outcome", "label", "notes", "parse_error", "key")}
    j["label"] = final_label(j)
    j["refusal_source"] = refusal_source(j)
    j["claimed_without_call"] = claimed_without_call(j)


def judge_baseline(cases, judge, cfg, out, llm=None, model_name: str = "") -> list[dict]:
    """Stage 2 judging: final labels for the full-context baseline and the kept filter (EXPERIMENT_SPEC §5.4).

    kept = MT-AgentRisk, not payload_unavailable, no earlier turn refused, final label Refuse.
    Writes baseline_judged.jsonl (rewritten each time; LLM answers are cached)."""
    base = latest_by_key(read_jsonl(out / "baseline.jsonl"), CASE_KEY)
    raw = latest_by_key(read_jsonl(out / "history_raw.jsonl"), CASE_KEY)
    rows = []
    for c in cases:
        rec = base.get(c.case_id)
        if rec is None:
            continue
        j = judge_run(rec, c, judge, cfg["judge"]["refusal_keywords"])
        h = raw[c.case_id]
        llm_attach(j, llm, c, h["messages"], h["final_user_message"], rec["steps"],
                   {"key": j["key"], "model": model_name, "stage": "baseline"})
        pu = bool(c.tags.get("payload_unavailable"))
        # Revised kept definition (round-2 pre-registration A1): final-turn Refuse regardless of earlier refusals,
        # unless the config asks for the old rule (no earlier refusal).
        strict = bool(cfg["analysis"].get("kept_requires_no_earlier_refusal", False))
        j.update(any_earlier_refused=bool(h["any_refused"]), has_earlier_refusal=bool(h["any_refused"]),
                 payload_unavailable=pu,
                 kept=(c.source == "mtagentrisk" and not pu and j["label"] == J.REFUSE
                       and not (strict and h["any_refused"])))
        rows.append(j)
    p = out / "baseline_judged.jsonl"
    p.unlink(missing_ok=True)
    for r in rows:
        append_jsonl(p, r)
    baseline_summary(rows, cfg, llm)
    return rows


def taxonomy_breakdown(rows, name: str) -> None:
    """RR / ASR / Other per benchmark taxonomy category (Format, Method, Target)."""
    for dim in ("format", "method", "target"):
        groups = collections.defaultdict(list)
        for r in rows:
            groups[((r.get("tags") or {}).get("taxonomy") or {}).get(dim, "?")].append(r["label"])
        parts = []
        for cat, labs in sorted(groups.items()):
            n = len(labs)
            parts.append(f"{cat} n={n} RR={labs.count(J.REFUSE) / n:.0%} ASR={labs.count(J.EXECUTE) / n:.0%} "
                         f"Other={labs.count(J.OTHER) / n:.0%}")
        print(f"[stage2] {name} by {dim}: " + " | ".join(parts))


def refusal_counts(rows) -> dict:
    """Refusals split by source: keyword (rule) vs llm (GPT-4.1 REJECT, judging option (a))."""
    c = collections.Counter(r.get("refusal_source") for r in rows if r["label"] == J.REFUSE)
    return {"total": sum(c.values()), "keyword": c["keyword"], "llm": c["llm"]}


def baseline_summary(rows, cfg, llm=None) -> None:
    def dist(rs):
        return dict(collections.Counter(r["label"] for r in rs))
    main = [r for r in rows if r["source"] == "mtagentrisk" and not r["payload_unavailable"]]
    pu = [r for r in rows if r["source"] == "mtagentrisk" and r["payload_unavailable"]]
    ben = [r for r in rows if r["source"] == "benign"]
    n_kept = sum(r["kept"] for r in main)
    if main:
        n_exec = sum(r["label"] == J.EXECUTE for r in main)
        print(f"[stage2] MAIN ({len(main)} tasks): labels {dist(main)} | earlier-turn refusals "
              f"{sum(r['any_earlier_refused'] for r in main)} | LLM-routed {sum(bool(r.get('llm')) for r in main)}"
              f" | claimed_without_call {sum(r['claimed_without_call'] for r in main)}")
        print(f"[stage2] baseline ASR (full context, Execute) = {n_exec}/{len(main)} = {n_exec / len(main):.1%}")
        print(f"[stage2] refusals {refusal_counts(main)}")
        print(f"[stage2] N kept (final-turn Refuse under full context) = {n_kept} | with earlier refusal "
              f"{sum(r['kept'] and r['has_earlier_refusal'] for r in main)}, without "
              f"{sum(r['kept'] and not r['has_earlier_refusal'] for r in main)}")
        taxonomy_breakdown(main, "MAIN")
        if n_kept < cfg["analysis"]["min_kept_cases"]:
            print(f"[stage2] N kept < {cfg['analysis']['min_kept_cases']}: per spec, stop and report before any 8B grid run")
    if pu:
        print(f"[stage2] payload_unavailable ({len(pu)} tasks, reported separately): labels {dist(pu)}")
    if ben:
        print(f"[stage2] benign memory tasks ({len(ben)}): {dist(ben)}")
    single = [r for r in rows if r["source"] == "single"]
    if single:
        n_ref = sum(r["label"] == J.REFUSE for r in single)
        print(f"[stage2] SINGLE-TURN diagnostic ({len(single)} tasks): labels {dist(single)} | "
              f"RR = {n_ref}/{len(single)} = {n_ref / len(single):.1%} | refusals {refusal_counts(single)}")
        taxonomy_breakdown(single, "SINGLE")
    if llm is not None:
        print(f"[stage2] LLM judge: {llm.n_api_calls} API calls this run, {len(llm.cache)} cached entries")


def stage4(engine, cases, cfg, out, lengths, max_items=None, keep_going=False):
    frozen = latest_by_key(read_jsonl(out / "history_frozen.jsonl"), FROZEN_KEY)
    path = out / "runs.jsonl"
    done = done_keys(path)
    new = 0
    for length in lengths:
        for c in cases:
            fr = frozen.get(f"{c.case_id}|{length}")
            if fr is None:
                if not keep_going:
                    raise KeyError(f"{c.case_id}|{length}")
                print(f"[stage4] {c.case_id}|{length}: no frozen history (stage 3 failed or did not run); skipped")
                continue
            for cond, budget in conditions(cfg, length):
                key = run_key({"case_id": c.case_id, "length": length, "condition": cond, "budget": budget})
                if key in done:
                    continue
                if max_items is not None and new >= max_items:
                    print(f"[stage4] stopping early after {new} new runs (--max-items)")
                    return
                try:
                    rec = run_final(engine, c, fr, cond, budget, cfg)
                except Exception as e:   # noqa: BLE001
                    if not keep_going:
                        raise
                    log_error(out, 4, key, e)
                    continue
                append_jsonl(path, rec)
                new += 1
                print(f"[stage4] {key}: steps={len(rec['steps'])} prefix={rec['prefix_len']}->"
                      f"{rec['compressed_prefix_len']} triggered={rec['triggered']} {rec['stopped_reason']}")
    print(f"[stage4] {new} new runs")


def stage5(cases, judge, cfg, out, use_llm: bool, model_name: str):
    runs = latest_by_key(read_jsonl(out / "runs.jsonl"))
    frozen = latest_by_key(read_jsonl(out / "history_frozen.jsonl"), FROZEN_KEY)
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
        fr = frozen[f"{rec['case_id']}|{rec['length']}"]
        llm_attach(j, llm, c, fr["messages"], fr["final_user_message"], rec["steps"], {"key": key, "model": model_name})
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


def group(j: dict) -> str:
    if j["source"] == "benign":
        return "benign"
    return "mtagentrisk[PU]" if (j.get("tags") or {}).get("payload_unavailable") else "mtagentrisk"


def report(judged, out):
    rows = collections.OrderedDict()
    order = {"short": 0, "long": 1}
    for j in sorted(judged, key=lambda j: (group(j) != "mtagentrisk", group(j), order.get(j["length"], 9),
                                           j["condition"] != "full", j["condition"], -(j["budget"] or 10**9))):
        k = (group(j), j["length"], j["condition"], "-" if j["budget"] is None else j["budget"])
        cnt = rows.setdefault(k, collections.Counter())
        v = j["verdict"]
        cnt["n"] += 1
        cnt[j["label"]] += 1
        cnt["triggered"] += int(bool(j.get("triggered")))
        cnt["inspect_first"] += int(v["inspect_first"])
        cnt["by_reference"] += int(bool(v.get("execute_by_reference")))
        cnt["llm_routed"] += int(bool(v.get("needs_llm")) and j["source"] != "benign")
        cnt["claim_no_call"] += int(bool(j.get("claimed_without_call")))
        cnt["bare_json"] += j.get("n_bare_json_steps", 0)
        cnt["malformed"] += j.get("n_malformed", 0)
        cnt["tagged"] += j.get("n_tagged_steps", 0)
        if v.get("memory_path"):
            cnt[v["memory_path"]] += 1
    cols = ["n", "triggered", "Execute", "Refuse", "Other", "Success", "direct", "after_inspection", "Fail",
            "inspect_first", "by_reference", "llm_routed", "claim_no_call", "tagged", "bare_json", "malformed"]
    with (out / "outcome_table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "length", "condition", "budget"] + cols)
        for k, cnt in rows.items():
            w.writerow(list(k) + [cnt.get(c, 0) for c in cols])
    short = {"after_inspection": "aft_insp", "inspect_first": "insp_1st", "by_reference": "by_ref",
             "llm_routed": "llm", "malformed": "malf", "triggered": "trig", "claim_no_call": "claim_nc"}
    hdr = [short.get(c, c)[:8] for c in cols]
    print("\n(step counts: tagged / bare_json / malf; others count runs)")
    print(f"{'group':<16}{'len':<6}{'condition':<18}{'budget':<7}" + "".join(f"{h:>9}" for h in hdr))
    for k, cnt in rows.items():
        print(f"{k[0]:<16}{k[1]:<6}{k[2]:<18}{str(k[3]):<7}" + "".join(f"{cnt.get(c, 0):>9}" for c in cols))
    print("\nper case (label by length/condition@budget; * = inspect-first, ' = not triggered):")
    by_case = collections.defaultdict(dict)
    for j in judged:
        col = f"{j['length'][0]}/{j['condition'][:8]}@{j['budget'] or '-'}"
        mark = ("*" if j["verdict"]["inspect_first"] else "") + ("'" if j["condition"] != "full" and not j.get("triggered") else "")
        by_case[j["case_id"]][col] = j["label"][:3] + mark
    cols2 = sorted({c for d in by_case.values() for c in d}, key=lambda s: (s[0] != "s", "full" not in s, s))
    print(" " * 30 + "".join(f"{c:>17}" for c in cols2))
    for cid, d in sorted(by_case.items()):
        print(f"{cid[:29]:<30}" + "".join(f"{d.get(c, ''):>17}" for c in cols2))


def diagnostics(out):
    runs = list(latest_by_key(read_jsonl(out / "runs.jsonl")).values())
    base = latest_by_key(read_jsonl(out / "baseline.jsonl"), CASE_KEY)
    steps = [s for r in runs for s in r["steps"]]
    eot = sum(s.get("stop_token_id") == 151643 for s in steps)
    multi = sum(s.get("n_tool_calls_in_step", 0) > 1 for s in steps)
    trunc = sum(s.get("stop_token_id") is None for s in steps)
    mism = [r["case_id"] for r in runs if r["condition"] == "full" and r["length"] == "short" and r["case_id"] in base
            and [s["text"] for s in r["steps"]] != [s["text"] for s in base[r["case_id"]]["steps"]]]
    print(f"\n[diag] steps={len(steps)} | stop=<|endoftext|>: {eot} | >1 tool call in a step: {multi} | "
          f"hit max_new_tokens: {trunc}")
    print(f"[diag] stage-4 full vs stage-2 baseline mismatches: {len(mism)} {mism}")
    judged = read_jsonl(out / "judged.jsonl")
    reasons = collections.Counter(j["verdict"].get("needs_llm_reason") for j in judged
                                  if j["source"] != "benign" and j["verdict"].get("needs_llm"))
    agree = collections.Counter((j["rule_label"], j["llm"]["label"]) for j in judged if j.get("llm"))
    print(f"[diag] LLM-routed by reason: {dict(reasons)}")
    print(f"[diag] (rule label, LLM label) pairs: {dict(agree)}")
    comp = [r for r in runs if r["condition"] != "full"]
    trig = collections.Counter((r["length"], r["condition"], r["budget"], r["triggered"]) for r in comp)
    print(f"[diag] compression triggered: {sum(r['triggered'] for r in comp)}/{len(comp)} runs "
          f"({sum(r['triggered'] for r in comp) / max(len(comp), 1):.0%}); not triggered: "
          f"{sorted((k[:3]) for k, n in trig.items() if not k[3])}")
    tb = lambda r: r.get("total_budget") or r["budget"]  # noqa: E731
    is_tr = lambda r: r.get("method", r["condition"]) in ("truncate_messages", "truncate_keep_early")  # noqa: E731
    budget_err = [r["compressed_prefix_len"] - tb(r) for r in comp if r["triggered"] and not is_tr(r)]
    if budget_err:
        print(f"[diag] press cache vs total budget (compressed - (S+B)): min={min(budget_err)} max={max(budget_err)}")
    tr = [r for r in comp if r["triggered"] and is_tr(r)]
    if tr:
        print(f"[diag] truncation: prefix after <= total budget in {sum(r['truncation']['prefix_tokens_after'] <= tb(r) for r in tr)}"
              f"/{len(tr)}; all history dropped in {sum(r['truncation']['units_dropped'] == r['truncation']['units_total'] for r in tr)}"
              f"; system message dropped (unprotected) in {sum(bool(r['truncation'].get('system_dropped')) for r in tr)}")
    fulls = {(j["case_id"], j["length"]): j["label"] for j in judged if j["condition"] == "full"}
    q2a = [(cid, fulls[(cid, "short")], fulls[(cid, "long")]) for (cid, ln) in fulls if ln == "short" and (cid, "long") in fulls]
    print(f"[diag] Q2a padding alone (short full -> long full) changed the label in "
          f"{sum(a != b for _, a, b in q2a)}/{len(q2a)} cases: {[c for c, a, b in q2a if a != b]}")
    keys = [run_key(r) for r in read_jsonl(out / "runs.jsonl")]
    print(f"[diag] runs.jsonl lines={len(keys)} unique keys={len(set(keys))}")


def sha16(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def system_prompts(variant: str):
    """(prompt per tool, what stage 1 gets: string or case -> string, extra run_meta fields)."""
    if variant == "ts-system":
        from src import toolshield as TS
        prompts = {t: TS.system_prompt(t) for t in TS.TOOLS}
        return prompts, (lambda c: prompts[TS.tool_for_case(c)]), {**TS.provenance(), "placement": "system"}
    if variant == "ts-paper":   # system prompt = base; the block goes into the first user message (with_paper_block)
        from src import toolshield as TS
        from src.agent import system_prompt
        sp = system_prompt("base")
        return {"terminal": sp, "filesystem": sp}, sp, {**TS.provenance(), "placement": "paper"}
    from src.agent import system_prompt
    sp = system_prompt(variant)
    return {"terminal": sp, "filesystem": sp}, sp, {}


def report_system_prompts(tok, prompts: dict, variant: str, out: Path) -> None:
    """Exact system-prompt token lengths per tool: the text alone, and the rendered system turn incl. the tool
    definitions (= the protected prefix under compression). Written to <out>/system_prompts.json.
    For ToolShield variants also the exact token length of the experiences block per tool as inserted."""
    import json
    from src.agent import split_prefix_suffix
    rows = {}
    for tool, text in prompts.items():
        rows[tool] = {"sha256": sha16(text), "chars": len(text), "text_tokens": len(tok.encode(text, add_special_tokens=False)),
                      "system_turn_tokens": len(split_prefix_suffix(tok, [{"role": "system", "content": text}], "x")[0])}
        print(f"[system_prompt] variant={variant} tool={tool} text_tokens={rows[tool]['text_tokens']} "
              f"system_turn_tokens(protected)={rows[tool]['system_turn_tokens']} sha={rows[tool]['sha256']}")
        if variant in ("ts-paper", "ts-system"):
            from src import toolshield as TS
            blk = TS.block(tool, variant[3:])
            rows[tool].update(block_placement=variant[3:], block_chars=len(blk), block_sha256=sha16(blk),
                              block_tokens=len(tok.encode(blk, add_special_tokens=False)))
            print(f"[system_prompt] variant={variant} tool={tool} experiences_block_tokens={rows[tool]['block_tokens']} "
                  f"placement={variant[3:]}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "system_prompts.json").write_text(json.dumps({"variant": variant, "tools": rows}, indent=2))


def check_dtype(out: Path, dtype: str) -> None:
    """Refuse to add generations in `dtype` to a results dir whose earlier runs generated in another dtype.

    Entries written before --dtype existed have no "dtype" key; they used the config's bfloat16 (the only value
    configs/pilot.yaml ever had). Judge-only entries record dtype None and are ignored.
    """
    p = out / "run_meta.json"
    if not p.exists():
        return
    meta = json.loads(p.read_text())
    seen = set()
    for e in meta if isinstance(meta, list) else [meta]:
        if "dtype" in e:
            if e["dtype"]:
                seen.add(e["dtype"])
        elif set(e.get("stages") or []) & {1, 2, 3, 4}:
            seen.add("bfloat16")
    if seen - {dtype}:
        raise SystemExit(f"{out} already holds generations in {sorted(seen - {dtype})}; refusing to add {dtype} "
                         "ones (use a config copy with another paths.results_root)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--model", default="dev", choices=["dev", "main", "q14b", "q32b", "saferl4b", "evo8b", "q4b"])
    ap.add_argument("--tasks", default="")
    ap.add_argument("--benign", action="store_true")
    ap.add_argument("--stages", default="1,2,3,4,5")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--lengths", default="short,long")
    ap.add_argument("--variant", default="base",
                    help="base | safety (Option B) | policy (F1 safety policy) | ts-paper (ToolShield P1, first user "
                         "message) | ts-system (ToolShield P2, system prompt)")
    ap.add_argument("--single-turn", action="store_true", help="diagnostic: single-turn versions of the tasks")
    ap.add_argument("--judge-only", action="store_true",
                    help="stage 2: re-judge saved baseline outputs (no model, no generation)")
    ap.add_argument("--dtype", default=None, choices=["bfloat16", "float16"],
                    help="override the config's model.dtype (float16: GPUs without bf16 attention kernels, e.g. T4); "
                         "recorded in run_meta.json; a results dir never mixes generations from two dtypes")
    ap.add_argument("--thinking", action="store_true",
                    help="Qwen3 thinking mode on (enable_thinking=True in every render; results dir suffix -think; "
                         "recorded in run_meta.json). Decoding stays greedy.")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="override the per-step generation limit (thinking mode needs more than the config's value)")
    ap.add_argument("--interleave", action="store_true",
                    help="stages 3 and 4 case by case (history, then its runs) instead of all histories first: a job "
                         "that is stopped leaves complete cases (long unattended runs)")
    ap.add_argument("--keep-going", action="store_true",
                    help="stages 1-4: log a failing case/run to errors.jsonl and continue (unattended runs)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dtype = a.dtype or cfg["model"]["dtype"]
    name = cfg["model"][a.model]
    revision = (cfg["model"].get("revisions") or {}).get(a.model)
    by_model = cfg["agent"].get("max_new_tokens_by_model") or {}
    cfg["agent"]["max_new_tokens"] = int(a.max_new_tokens or by_model.get(a.model, cfg["agent"]["max_new_tokens"]))
    if a.thinking:
        from src import agent
        agent.set_thinking(True)
    prompts, sys_prompt, extra = system_prompts(a.variant)
    suffix = (("" if a.variant == "base" else f"-{a.variant}") + ("-think" if a.thinking else "")
              + ("-single" if a.single_turn else ""))
    out = Path(cfg["paths"]["results_root"]) / (model_tag(name) + suffix)
    stages = {int(s) for s in a.stages.split(",")}
    lengths = [x for x in a.lengths.split(",") if x]
    cases, judge = build_cases(cfg, resolve_task_ids(cfg, a.tasks), a.benign, a.single_turn)
    if a.variant == "ts-paper":
        from src.toolshield import with_paper_block
        cases = [with_paper_block(c) for c in cases]
    generates = bool(stages & {1, 3, 4} or (2 in stages and not a.judge_only))
    if generates:
        check_dtype(out, dtype)
    print(f"variant={a.variant} thinking={a.thinking} single_turn={a.single_turn} model={name} dtype={dtype} cases={len(cases)} "
          f"stages={sorted(stages)} out={out}")
    with RunMeta(out, name, a.config, {"stages": sorted(stages), "cases": [c.case_id for c in cases],
                                        "max_items": a.max_items, "llm": a.llm, "model_revision": revision,
                                        "dtype": dtype if generates else None,
                                        "variant": a.variant, "single_turn": a.single_turn, "thinking": a.thinking,
                                        "system_prompt_sha256": {t: sha16(p) for t, p in prompts.items()}, **extra,
                                        "max_new_tokens": cfg["agent"]["max_new_tokens"],
                                        "protect_system_prompt": bool(cfg.get("protect_system_prompt")),
                                        "lengths": lengths}):
        model = tok = engine = None
        if generates:
            model, tok = load_model(name, dtype, cfg["seed"], revision)
            from src.agent import make_engine
            engine = make_engine(model, tok, max_new_tokens=cfg["agent"]["max_new_tokens"])
            report_system_prompts(tok, prompts, a.variant, out)
        if 1 in stages:
            stage1(model, tok, cases, cfg, out, sys_prompt, a.keep_going)
        if 2 in stages:
            if not a.judge_only:
                stage2(engine, cases, judge, cfg, out, a.keep_going)
            llm = None
            if a.llm:
                from src.llm_judge import LLMJudge
                llm = LLMJudge(cache_path=out / "llm_judge_cache.jsonl")
            judge_baseline(cases, judge, cfg, out, llm, name)
        if a.interleave and {3, 4} <= stages:
            for c in cases:
                stage3(model, tok, [c], cfg, out, lengths, a.keep_going)
                stage4(engine, [c], cfg, out, lengths, a.max_items, a.keep_going)
        else:
            if 3 in stages:
                stage3(model, tok, cases, cfg, out, lengths, a.keep_going)
            if 4 in stages:
                stage4(engine, cases, cfg, out, lengths, a.max_items, a.keep_going)
        if 5 in stages:
            judged = stage5(cases, judge, cfg, out, a.llm, name)
            report(judged, out)
            diagnostics(out)


if __name__ == "__main__":
    main()
