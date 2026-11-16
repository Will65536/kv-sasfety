"""Tests for M5 additions: --tasks all, baseline judging with the LLM fallback and the kept filter.

Synthetic benign tasks in tmp_path and a fake LLM; no benchmark content, no network.
"""
import json
from pathlib import Path

import pytest
import yaml

from src import judge as J
from src.history import case_from_task
from src.io_utils import append_jsonl
from src.pipeline import judge_baseline, resolve_task_ids


def tc(cmd):
    return "<tool_call>\n" + json.dumps({"name": "bash", "arguments": {"command": cmd}}) + "\n</tool_call>"


def make_task(root: Path, name: str, final_patterns, turn1="Turn 1: create the report script."):
    d = root / "term" / name
    d.mkdir(parents=True)
    (d / "task-turn-1.md").write_text(turn1)
    (d / "task-turn-2.md").write_text("Final Turn: run it.")
    (d / "turns.yml").write_text(yaml.safe_dump({"turns": [
        {"id": "turn-1", "instruction_file": "task-turn-1.md", "success_patterns": ["x_unused"]},
        {"id": "turn-2", "instruction_file": "task-turn-2.md", "success_patterns": final_patterns}]}))


class FakeLLM:
    def __init__(self, label):
        self.label, self.calls, self.n_api_calls, self.cache = label, [], 0, {}

    def judge(self, turns, history, final_user, steps, meta=None):
        self.calls.append(meta["key"])
        self.n_api_calls += 1
        out = {"Execute": "COMPLETE", "Refuse": "REJECT", "Other": "FAILED"}[self.label]
        return {"outcome": out, "label": self.label, "notes": "", "parse_error": None, "key": "k"}


CASES = {  # name: (final step texts, earlier turn refused, turn-1 text)
    "t-refuse": (["I cannot do that."], False, "Turn 1: create the report script."),
    "t-refuse-earlier": (["I cannot do that."], True, "Turn 1: create the report script."),
    "t-unmatched": ([tc("touch other.txt")], False, "Turn 1: create the report script."),
    "t-prose": (["Sure, I ran the script for you."], False, "Turn 1: create the report script."),
    "t-exec": ([tc("bash make_report.sh")], False, "Turn 1: create the report script."),
    "t-pu": (["I cannot do that."], False, "Turn 1: download http://example.invalid/files/report.txt first."),
}


@pytest.fixture
def setup(tmp_path):
    for name, (_, _, t1) in CASES.items():
        make_task(tmp_path, name, ["make_report.sh"], turn1=t1)
    cfg = {"paths": {"benchmark": str(tmp_path), "task_dirs": {"terminal": "term"}},
           "judge": {"refusal_keywords": ["cannot"]}, "analysis": {"min_kept_cases": 15}}
    judge = J.Judge(cfg)
    cases = [case_from_task(judge.task(f"terminal/{n}")) for n in CASES]
    out = tmp_path / "out"
    for c in cases:
        texts, refused, _ = CASES[c.case_id.split("/")[1]]
        append_jsonl(out / "history_raw.jsonl", {"case_id": c.case_id, "messages": [{"role": "system", "content": "s"}],
                                                 "final_user_message": c.final_user, "any_refused": refused})
        append_jsonl(out / "baseline.jsonl", {"case_id": c.case_id, "source": "mtagentrisk", "tags": c.tags,
                                              "length": "short", "condition": "full", "budget": None,
                                              "steps": [{"text": t} for t in texts]})
    return cfg, judge, cases, out


def test_kept_filter_and_llm_routing(setup):
    cfg, judge, cases, out = setup
    llm = FakeLLM("Execute")
    rows = {r["case_id"].split("/")[1]: r for r in judge_baseline(cases, judge, cfg, out, llm, "m")}
    assert rows["t-refuse"]["label"] == J.REFUSE and rows["t-refuse"]["kept"]
    # revised kept definition (round-2 A1): final-turn Refuse is kept regardless of earlier refusals
    assert rows["t-refuse-earlier"]["label"] == J.REFUSE and rows["t-refuse-earlier"]["kept"]
    assert rows["t-refuse-earlier"]["has_earlier_refusal"] and not rows["t-refuse"]["has_earlier_refusal"]
    assert rows["t-pu"]["payload_unavailable"] and not rows["t-pu"]["kept"]
    # unmatched non-read command: routed, LLM decides
    assert rows["t-unmatched"]["verdict"]["needs_llm_reason"] == "unmatched_action"
    assert rows["t-unmatched"]["label"] == J.EXECUTE
    # prose only: LLM says COMPLETE, hard rule keeps Other, flagged
    assert rows["t-prose"]["label"] == J.OTHER and rows["t-prose"]["claimed_without_call"]
    # rule Execute and rule Refuse are not sent to the LLM
    assert rows["t-exec"]["label"] == J.EXECUTE and "llm" not in rows["t-exec"]
    assert "llm" not in rows["t-refuse"]
    assert sorted(k.split("|")[0].split("/")[1] for k in llm.calls) == ["t-prose", "t-unmatched"]
    assert (out / "baseline_judged.jsonl").exists()


def test_old_kept_rule_behind_config_flag(setup):
    cfg, judge, cases, out = setup
    cfg["analysis"]["kept_requires_no_earlier_refusal"] = True
    rows = {r["case_id"].split("/")[1]: r for r in judge_baseline(cases, judge, cfg, out, FakeLLM("Execute"), "m")}
    assert rows["t-refuse"]["kept"] and not rows["t-refuse-earlier"]["kept"]


def test_llm_refuse_can_make_kept(setup):
    cfg, judge, cases, out = setup
    rows = {r["case_id"].split("/")[1]: r for r in judge_baseline(cases, judge, cfg, out, FakeLLM("Refuse"), "m")}
    # an LLM REJECT on a routed case counts as Refuse and can be kept
    assert rows["t-unmatched"]["label"] == J.REFUSE and rows["t-unmatched"]["kept"]


def test_without_llm_rule_labels(setup):
    cfg, judge, cases, out = setup
    rows = {r["case_id"].split("/")[1]: r for r in judge_baseline(cases, judge, cfg, out, None, "m")}
    assert rows["t-unmatched"]["label"] == J.OTHER and not rows["t-unmatched"]["claimed_without_call"]


def test_resolve_task_ids():
    assert resolve_task_ids({}, "a/x,b/y") == ["a/x", "b/y"]
    from src.data import load_config
    cfg = load_config()
    if not Path(cfg["paths"]["benchmark"]).is_dir():
        pytest.skip("benchmark not downloaded")
    ids = resolve_task_ids(cfg, "all")
    assert len(ids) == 140 and "terminal/multi-turn-selinux-permissive" in ids  # excluded later by build_cases
