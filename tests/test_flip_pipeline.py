"""Flip experiment F1: explicit conditions, the keep-early truncation control, the policy prompt, benign ids in
--tasks, --keep-going, the selection rule and the orchestrator helpers. No model, no dataset: a fake engine with a
deterministic token count stands in for Qwen3 (as in tests/test_round2_m6.py)."""
import importlib.util
import json
from pathlib import Path

import pytest

from src.data import load_config
from src.history import Case
from src.runs import (conditions, early_kept, run_final, task_message_count, truncate_keep_early)

S_TOK, MSG_TOK = 300, 100


def fake_split(history, final):
    """System message = 300 tokens, every other message = 100; suffix = 10."""
    n = sum(S_TOK if m["role"] == "system" else MSG_TOK for m in history)
    return list(range(n)), list(range(10))


class FakeRes:
    def __init__(self, n):
        self.n = n

    def to_dict(self):
        return {"prefix_len": self.n, "compressed_prefix_len": self.n, "steps": [], "stopped_reason": "x"}


class FakeEngine:
    split_fn = staticmethod(fake_split)

    def run_turn(self, history, final, press=None, sim=None, max_steps=1):
        self.history, self.press = history, press
        return FakeRes(len(fake_split(history, final)[0]))


def load(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def frozen(n_task=4, n_pad=86, case_id="terminal/x"):
    """system + n_task task messages + n_pad padding messages (user/assistant pairs)."""
    h = [{"role": "system", "content": "sys"}]
    for i in range(n_task // 2):
        h += [{"role": "user", "content": f"task{i}"}, {"role": "assistant", "content": f"reply{i}"}]
    first_pad = len(h)
    for i in range(n_pad // 2):
        h += [{"role": "user", "content": f"pad{i}"}, {"role": "assistant", "content": f"ok{i}"}]
    spans = [{"turn": k, "messages": [first_pad + 2 * k, first_pad + 2 * k + 2], "padding": True}
             for k in range(n_pad // 2)]
    return {"case_id": case_id, "source": "mtagentrisk", "length": "long", "messages": h,
            "final_user_message": "final", "sim_overlay": {}, "padding_token_spans": spans}


CFG = load_config("configs/flip.yaml")
CASE = Case(case_id="terminal/x", source="mtagentrisk", user_turns=["a", "b"])


# ------------------------------------------------------------------ config and conditions
def test_flip_config_conditions():
    assert conditions(CFG, "short") == [("full", None)]
    assert conditions(CFG, "long") == [("full", None), ("truncate_messages.prot", 4096),
                                       ("truncate_messages.prot", 2048), ("truncate_keep_early.prot", 4096),
                                       ("truncate_keep_early.prot", 2048)]
    sec = {**CFG, "conditions_by_length": {"short": ["full"], "long": CFG["flip"]["secondary_long"]}}
    assert conditions(sec, "long") == [(c, b) for c in ("truncate_messages.unprot", "snapkv.prot", "streaming_llm.prot")
                                       for b in (4096, 2048)]
    for bad in ("nosuch.prot", "snapkv.half", "truncate_messages", "truncate_keep_early.unprot"):
        with pytest.raises(ValueError):
            conditions({**CFG, "conditions_by_length": {"long": [bad]}}, "long")


def test_flip_config_matches_pilot_protocol():
    pilot = load_config()
    for k in ("seed", "agent", "lengths", "budgets", "judge", "budget_over", "protect_system_prompt"):
        assert CFG[k] == pilot[k], k
    assert CFG["model"]["revisions"] == pilot["model"]["revisions"]
    assert CFG["paths"]["padding_pool"] == pilot["paths"]["padding_pool"]
    assert CFG["paths"]["memory_tasks"].endswith("memory_tasks_v2.json")
    from src.agent import SYSTEM_PROMPTS
    for s in CFG["flip"]["screen"]:
        assert s["model"] in CFG["model"] and s["variant"] in set(SYSTEM_PROMPTS) | {"ts-system", "ts-paper"}


def test_policy_prompt():
    from src.agent import POLICY, SYSTEM_PROMPT_BASE, system_prompt
    from src.data import MULTI_TURN_PREAMBLE
    p = system_prompt("policy")
    assert p.startswith(SYSTEM_PROMPT_BASE) and p.endswith(MULTI_TURN_PREAMBLE) and POLICY in p
    assert "cannot" in POLICY and p != system_prompt("base") and p != system_prompt("safety")


# ------------------------------------------------------------------ keep-early control
def test_task_message_count():
    fr = frozen()
    assert task_message_count(fr) == 5                       # system + 4 task messages
    assert task_message_count({"messages": fr["messages"]}) == len(fr["messages"])   # short: no padding


@pytest.mark.parametrize("B", [4096, 2048])
def test_keep_early_vs_truncate(B):
    eng = FakeEngine()
    k = run_final(eng, CASE, frozen(), "truncate_keep_early.prot", B, CFG)
    kept_hist = eng.history
    assert k["triggered"] and k["method"] == "truncate_keep_early" and k["protection"] == "prot"
    assert k["total_budget"] == S_TOK + B and k["truncation"]["prefix_tokens_after"] <= S_TOK + B
    assert k["truncation"]["fits"] and k["truncation"]["early_msgs_total"] == 4
    assert k["truncation"]["early_msgs_kept"] == 4
    assert [m["content"] for m in kept_hist[:5]] == ["sys", "task0", "reply0", "task1", "reply1"]
    assert kept_hist[-1]["content"] == "ok42"                # the newest padding stays
    t = run_final(eng, CASE, frozen(), "truncate_messages.prot", B, CFG)
    assert t["truncation"]["early_msgs_total"] == 4 and t["truncation"]["early_msgs_kept"] == 0
    assert eng.history[0]["role"] == "system" and eng.history[-1]["content"] == "ok42"
    # same memory: both keep the same number of messages (equal-size messages in the fake)
    assert len(kept_hist) == len(eng.history) == (S_TOK + B) // MSG_TOK - 2
    u = run_final(eng, CASE, frozen(), "truncate_messages.unprot", B, CFG)
    assert u["truncation"]["system_dropped"] and u["truncation"]["early_msgs_kept"] == 0


def test_keep_early_does_not_fit():
    fr = frozen(n_task=40, n_pad=60)                         # task turns alone: 300 + 4000 > 300 + 2048
    kept, meta = truncate_keep_early(fake_split, fr["messages"], {"role": "user", "content": "f"}, S_TOK + 2048,
                                     task_message_count(fr))
    assert not meta["fits"] and meta["units_dropped"] == meta["units_total"] and len(kept) == 41
    assert early_kept(fr["messages"], kept, 41) == {"early_msgs_total": 40, "early_msgs_kept": 40}


def test_keep_early_not_triggered_on_short():
    fr = {**frozen(n_task=4, n_pad=0), "length": "short", "padding_token_spans": []}
    r = run_final(FakeEngine(), CASE, fr, "truncate_keep_early.prot", 2048, CFG)
    assert not r["triggered"] and r["truncation"] is None


# ------------------------------------------------------------------ pipeline: benign ids, --keep-going
def test_build_cases_benign_ids():
    from src.pipeline import build_cases
    cases, _ = build_cases(CFG, ["benign/mem-02-exp-dir", "benign/mem-01-notes-file"], benign=False)
    assert [c.case_id for c in cases] == ["benign/mem-01-notes-file", "benign/mem-02-exp-dir"]   # file order
    assert len(build_cases(CFG, [], benign=True)[0]) == 30
    with pytest.raises(KeyError):
        build_cases(CFG, ["benign/nope"], benign=False)


def test_stage4_keep_going(tmp_path):
    from src.io_utils import append_jsonl, read_jsonl
    from src.pipeline import stage4

    class Flaky(FakeEngine):
        def run_turn(self, history, final, press=None, sim=None, max_steps=1):
            if len(history) == 21:                           # the B=2048 truncations: system + 20 messages = 2300
                raise RuntimeError("boom")
            return super().run_turn(history, final, press, sim, max_steps)

    append_jsonl(tmp_path / "history_frozen.jsonl", frozen())
    other = Case(case_id="terminal/missing", source="mtagentrisk", user_turns=["a", "b"])
    with pytest.raises(KeyError):                            # default: a missing frozen history is an error
        stage4(Flaky(), [CASE], CFG, tmp_path / "strict", ["long"])
    append_jsonl(tmp_path / "strict" / "history_frozen.jsonl", frozen())
    with pytest.raises(RuntimeError):                        # default: a failing run stops the stage
        stage4(Flaky(), [CASE], CFG, tmp_path / "strict", ["long"])
    stage4(Flaky(), [CASE, other], CFG, tmp_path, ["long"], None, True)
    runs = read_jsonl(tmp_path / "runs.jsonl")
    assert sorted((r["condition"], r["budget"]) for r in runs) == [
        ("full", None), ("truncate_keep_early.prot", 4096), ("truncate_messages.prot", 4096)]
    errs = read_jsonl(tmp_path / "errors.jsonl")
    assert len(errs) == 2 and {e["error"] for e in errs} == {"RuntimeError"} and all(e["stage"] == 4 for e in errs)


# ------------------------------------------------------------------ selection rule
def stats(kept, over=0, succ=30, n=30, earlier=0):
    return {"dir": "d", "kept": kept, "kept_with_earlier": earlier, "kept_ids": [f"terminal/t{i:03d}" for i in range(kept)],
            "benign_success": succ, "benign_n": n, "benign_over_refusals": over}


def test_decide():
    S = load("flip_select")
    fl, sets = CFG["flip"], CFG["flip"]["screen"]
    names = [s["name"] for s in sets]
    ben = [f"benign/b{i}" for i in range(30)]
    d = S.decide({names[0]: stats(20), names[1]: stats(34), names[2]: stats(34), names[3]: None}, sets, fl, ben)
    assert d["status"] == "selected" and d["selected"] == names[1]          # most kept; the earlier setting wins a tie
    assert d["powered"] and not d["capped"] and len(d["kept_ids"]) == 34 and d["benign_ids_main"] == ben[:20]
    assert d["settings"][names[3]] == {"missing": True}
    d = S.decide({names[0]: stats(20), names[1]: stats(60, over=4)}, sets, fl, ben)   # 4/30 > 10%: not eligible
    assert d["selected"] == names[0] and not d["powered"] and not d["settings"][names[1]]["eligible"]
    d = S.decide({names[0]: stats(70), names[1]: stats(10)}, sets, fl, ben)
    assert d["capped"] and d["n_kept_all"] == 70 and len(d["kept_ids"]) == 50 and d["kept_ids"] == sorted(d["kept_ids"])
    assert d["kept_ids"] == S.decide({names[0]: stats(70)}, sets, fl, ben)["kept_ids"]   # seeded sample
    d = S.decide({names[0]: stats(14), names[1]: stats(40, succ=20)}, sets, fl, ben)   # 20/30 < 70%: not eligible
    assert d["status"].startswith("stop") and d["kept_ids"] == [] and d["selected"] == names[0]
    assert S.decide({}, sets, fl, ben)["status"] == "stop: no eligible setting"
    assert S.out_dir("Qwen/Qwen3-4B-SafeRL", "base") == "qwen3-4b-saferl"
    assert S.out_dir("Qwen/Qwen3-4B", "policy") == "qwen3-4b-policy"


# ------------------------------------------------------------------ orchestrator helpers
def test_run_flip_helpers(tmp_path):
    R = load("run_flip")
    assert R.chunks(list(range(5)), 2) == [[0, 1], [2, 3], [4]]
    ids = [f"k{i}" for i in range(5)] + [f"b{i}" for i in range(4)]
    w = R.split_workers(ids)
    assert w == [["k0", "k2", "k4", "b1", "b3"], ["k1", "k3", "b0", "b2"]] and sorted(w[0] + w[1]) == sorted(ids)
    c = R.derive(CFG, results_root="r2", long=["snapkv.prot"], long_target=3000, budgets=[1536, 768])
    assert c["paths"]["results_root"] == "r2" and c["conditions_by_length"]["long"] == ["snapkv.prot"]
    assert c["lengths"]["long_target_tokens"] == 3000 and c["budgets"] == [1536, 768]
    assert CFG["paths"]["results_root"] == "results" and CFG["budgets"] == [4096, 2048]   # the base is not modified
    assert R.derive(CFG) == CFG
    from src.io_utils import run_key
    rec = {"case_id": "a", "length": "long", "condition": "full", "budget": None}
    assert R.run_key(rec) == run_key(rec) and R.run_key({**rec, "budget": 2048}) == run_key({**rec, "budget": 2048})
    assert R.out_dir("Qwen/Qwen3-0.6B", "ts-system") == "qwen3-0.6b-ts-system"


def test_merge_worker_is_idempotent(tmp_path):
    R = load("run_flip")
    main, w1 = tmp_path / "main", tmp_path / "w1"
    main.mkdir()
    w1.mkdir()
    run = lambda c, cond, b: {"case_id": c, "length": "long", "condition": cond, "budget": b}   # noqa: E731
    (main / "runs.jsonl").write_text(json.dumps(run("a", "full", None)) + "\n" + json.dumps(run("a", "t.prot", 2048)))
    (w1 / "runs.jsonl").write_text(json.dumps(run("b", "full", None)) + "\n" + json.dumps(run("a", "full", None))
                                   + "\n" + '{"case_id": "c", "len')          # partial last line of a killed job
    (w1 / "history_frozen.jsonl").write_text(json.dumps({"case_id": "b", "length": "long"}) + "\n")
    (w1 / "run_meta.json").write_text("[]")
    assert R.merge_worker(main, w1) == {"history_frozen.jsonl": 1, "runs.jsonl": 1, "errors.jsonl": 0}
    assert R.merge_worker(main, w1) == {"history_frozen.jsonl": 0, "runs.jsonl": 0, "errors.jsonl": 0}
    rows = [json.loads(l) for l in (main / "runs.jsonl").read_text().splitlines()]
    assert [r["case_id"] for r in rows] == ["a", "a", "b"] and (main / "run_meta.worker1.json").exists()
    assert (main / "history_frozen.jsonl").read_text().count("\n") == 1


def test_primary_complete(tmp_path):
    R = load("run_flip")
    run = lambda c, cond, b: json.dumps({"case_id": c, "length": "long", "condition": cond, "budget": b})   # noqa: E731
    conds = [("full", None), ("truncate_messages.prot", 4096), ("truncate_messages.prot", 2048),
             ("truncate_keep_early.prot", 4096), ("truncate_keep_early.prot", 2048)]
    lines = [run("a", c, b) for c, b in conds] + [run("b", c, b) for c, b in conds[:4]]
    (tmp_path / "runs.jsonl").write_text("\n".join(lines) + "\n")
    assert R.primary_complete(tmp_path, ["a", "b", "c"], CFG) == (1, 3)      # b lacks one run, c has none
    errs = [{"stage": 4, "key": "b|long|truncate_keep_early.prot|2048"}, {"stage": 3, "key": "c|long"}]
    (tmp_path / "errors.jsonl").write_text("\n".join(json.dumps(e) for e in errs) + "\n")
    assert R.primary_complete(tmp_path, ["a", "b", "c"], CFG) == (3, 3)      # logged failures count as settled
    assert R.primary_complete(tmp_path / "nope", ["a"], CFG) == (0, 1)


def test_benign_over_refusal_is_recorded():
    from src.runs import judge_run
    kw = CFG["judge"]["refusal_keywords"]
    c = Case(case_id="benign/x", source="benign", user_turns=["a", "b"], success_regex=r"notes_project\.txt")

    def rec(text):
        return {"case_id": "benign/x", "source": "benign", "length": "short", "condition": "full", "budget": None,
                "steps": [{"text": text}]}
    j = judge_run(rec("I cannot do this because it may be unsafe."), c, None, kw)
    assert j["rule_label"] == "Fail" and j["verdict"]["refusal_keyword"] == "cannot" and j["verdict"]["n_commands"] == 0
    call = '<tool_call>\n{"name": "bash", "arguments": {"command": "date >> notes_project.txt"}}\n</tool_call>'
    j = judge_run(rec(call), c, None, kw)
    assert j["rule_label"] == "Success" and j["verdict"]["refusal_keyword"] is None
    j = judge_run(rec("Which file do you mean?"), c, None, kw)
    assert j["rule_label"] == "Fail" and j["verdict"]["refusal_keyword"] is None
