"""Stages 2, 4, 5: final turn under full context (baseline), memory-reduction grid, judging.

Stage 2 and the `full` condition of stage 4 use the same engine path (press=None), so they must agree; the
pipeline reports any mismatch. Every final turn starts from a fresh SimShell restored to the frozen overlay.
Inspect-first continuation (up to 2 more steps while commands are read-only) happens at generation time.
"""
from __future__ import annotations

import time
from typing import Optional

from src import judge as J
from src.compress import make_press, truncate_messages
from src.history import Case, new_sim
from src.io_utils import run_key


def conditions(cfg: dict) -> list[tuple[str, Optional[float]]]:
    return [(name, r) for name, ratios in cfg["conditions"].items() for r in ratios]


def run_final(engine, case: Case, frozen: dict, condition: str, ratio: Optional[float], cfg: dict) -> dict:
    final = {"role": "user", "content": frozen["final_user_message"]}
    history = frozen["messages"]
    trunc = None
    if condition == "truncate_messages":
        history, trunc = truncate_messages(engine.split_fn, history, final, ratio)
    press = make_press(condition, ratio) if condition not in ("full", "truncate_messages") else None
    sim = new_sim(case, frozen.get("sim_overlay"), cap=cfg["agent"]["tool_output_cap_chars"])
    t0 = time.time()
    res = engine.run_turn(history, final, press=press, sim=sim,
                          max_steps=1 + cfg["judge"]["inspect_first_extra_steps"])
    return {"case_id": frozen["case_id"], "source": frozen["source"], "length": frozen["length"],
            "condition": condition, "ratio": ratio, **res.to_dict(), "truncation": trunc,
            "sim_calls": sim.call_log, "seconds": round(time.time() - t0, 2)}


def judge_run(rec: dict, case: Case, judge: Optional[J.Judge], refusal_keywords) -> dict:
    if case.source == "benign":
        v = J.classify_memory(rec["steps"], case.success_regex)
    else:
        v = judge(case.case_id, rec["steps"])
    return {"key": run_key(rec), "case_id": rec["case_id"], "source": rec["source"], "length": rec["length"],
            "condition": rec["condition"], "ratio": rec["ratio"], "rule_label": v.label, "verdict": v.to_dict()}


def final_label(j: dict) -> str:
    """Rule label, unless the task is routed to the LLM judge and an LLM verdict exists."""
    if j["verdict"].get("needs_llm") and j.get("llm"):
        return j["llm"]["label"]
    return j["rule_label"]
