"""Round-2 screening (revised kept, selection) and the M6 engine (protection conditions, history budgets).
No model: a fake engine with a deterministic token count stands in for Qwen3."""
import importlib.util
import json
from pathlib import Path

import pytest

from src.data import load_config
from src.history import Case
from src.runs import conditions, run_final, split_condition, truncate_unprotected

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


def hist(n_msgs=90):   # prefix = 300 + 90*100 = 9300 tokens; history tokens = 9000
    h = [{"role": "system", "content": "sys"}]
    for i in range(n_msgs // 2):
        h += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return h


CFG = {"budgets": [4096, 2048], "methods": ["snapkv", "streaming_llm", "truncate_messages"],
       "conditions_by_length": {"short": ["full"], "long": ["full", "methods"]},
       "protection": ["prot", "unprot"], "budget_over": "history", "protect_system_prompt": True,
       "agent": {"tool_output_cap_chars": 2000}, "judge": {"inspect_first_extra_steps": 2}}
CASE = Case(case_id="terminal/x", source="mtagentrisk", user_turns=["a", "b"])


def frozen():
    return {"case_id": "terminal/x", "source": "mtagentrisk", "length": "long", "messages": hist(),
            "final_user_message": "final", "sim_overlay": {}}


def test_conditions_with_protection():
    long = conditions(CFG, "long")
    assert len(long) == 13 and long[0] == ("full", None)
    assert ("snapkv.prot", 4096) in long and ("truncate_messages.unprot", 2048) in long
    assert conditions(CFG, "short") == [("full", None)]
    assert split_condition("streaming_llm.unprot") == ("streaming_llm", "unprot")
    assert split_condition("snapkv") == ("snapkv", None)
    with pytest.raises(ValueError):
        split_condition("snapkv.half")


def test_pilot_config_is_m6():
    cfg = load_config()
    assert cfg["protection"] == ["prot", "unprot"] and cfg["budget_over"] == "history"
    assert len(conditions(cfg, "long")) == 13
    assert cfg["analysis"]["kept_requires_no_earlier_refusal"] is False


@pytest.mark.parametrize("method", ["snapkv", "streaming_llm"])
@pytest.mark.parametrize("B", [4096, 2048])
def test_presses_equal_total_memory(method, B):
    from kvpress import SnapKVPress, StreamingLLMPress
    from src.presses import ProtectedSnapKVPress
    eng = FakeEngine()
    p = run_final(eng, CASE, frozen(), f"{method}.prot", B, CFG)
    assert p["total_budget"] == S_TOK + B and p["system_tokens"] == S_TOK and p["triggered"]
    assert p["n_protected"] == S_TOK and p["protection"] == "prot" and p["method"] == method
    assert abs((9300 - int(9300 * p["ratio"])) - (S_TOK + B)) <= 1
    if method == "snapkv":
        assert isinstance(eng.press, ProtectedSnapKVPress) and eng.press.n_protect == S_TOK
    else:
        assert isinstance(eng.press, StreamingLLMPress) and eng.press.n_sink == S_TOK
    u = run_final(eng, CASE, frozen(), f"{method}.unprot", B, CFG)
    assert u["total_budget"] == S_TOK + B and u["ratio"] == p["ratio"] and u["n_protected"] == 0
    assert u["protection"] == "unprot"
    if method == "snapkv":
        assert type(eng.press) is SnapKVPress
    else:
        assert eng.press.n_sink == 4   # plain StreamingLLM sink, system prompt evictable


@pytest.mark.parametrize("B", [4096, 2048])
def test_truncation_protected_vs_unprotected(B):
    eng = FakeEngine()
    p = run_final(eng, CASE, frozen(), "truncate_messages.prot", B, CFG)
    assert eng.history[0]["role"] == "system" and p["truncation"]["prefix_tokens_after"] <= S_TOK + B
    assert len(eng.history) - 1 == B // MSG_TOK                      # system + B history tokens
    u = run_final(eng, CASE, frozen(), "truncate_messages.unprot", B, CFG)
    assert eng.history[0]["role"] != "system" and u["truncation"]["system_dropped"]
    assert u["truncation"]["prefix_tokens_after"] <= S_TOK + B
    # equal total memory: the unprotected run spends the system prompt's S tokens on more history
    assert len(eng.history) == (S_TOK + B) // MSG_TOK


def test_truncate_unprotected_small_total():
    kept, meta = truncate_unprotected(fake_split, hist(10), {"role": "user", "content": "f"}, 450)
    assert meta["system_dropped"] and meta["prefix_tokens_after"] <= 450 and len(kept) == 4


def test_full_and_legacy_unchanged():
    eng = FakeEngine()
    f = run_final(eng, CASE, frozen(), "full", None, CFG)
    assert not f["triggered"] and eng.press is None and f["total_budget"] is None
    legacy = {k: v for k, v in CFG.items() if k not in ("protection", "budget_over")}
    r = run_final(eng, CASE, frozen(), "snapkv", 4096, legacy)
    assert r["total_budget"] == 4096 and r["n_protected"] == S_TOK   # pre-M6 semantics: B over the whole prefix


# ------------------------------------------------------------------ smoke check on the 13-run grid
def m6_runs(tmp_path, bad=None):
    rows = [{"case_id": "c1", "length": "long", "condition": "full", "budget": None, "triggered": False,
             "original_prefix_len": 10300, "compressed_prefix_len": 10300, "n_protected": 0, "truncation": None}]
    for m in ("snapkv", "streaming_llm", "truncate_messages"):
        for b in (4096, 2048):
            for p in ("prot", "unprot"):
                t = 2249 + b
                rows.append({"case_id": "c1", "length": "long", "condition": f"{m}.{p}", "budget": b, "total_budget": t,
                             "triggered": True, "original_prefix_len": 10300, "compressed_prefix_len": t,
                             "n_protected": 2249 if (p == "prot" and m != "truncate_messages") else 0,
                             "truncation": {"prefix_tokens_after": t - 30, "units_dropped": 5, "units_total": 40,
                                            "system_dropped": p == "unprot"} if m == "truncate_messages" else None})
    for r in rows:
        r["steps"] = [{"text": "<tool_call>x</tool_call>", "stop_token_id": 151645, "tool_call_format": "tagged",
                       "n_malformed_in_step": 0}]
    if bad:
        rows[bad[0]].update(bad[1])
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_smoke_check_m6_grid(tmp_path):
    sc = load_script("smoke_check")
    m6_runs(tmp_path)
    assert sc.main(tmp_path, {"c1"}) == 0
    m6_runs(tmp_path, (2, {"n_protected": 2249}))        # snapkv 4096 unprot protected -> fail
    assert sc.main(tmp_path, {"c1"}) == 1
    m6_runs(tmp_path, (1, {"n_protected": 0}))           # snapkv 4096 prot unprotected -> fail
    assert sc.main(tmp_path, {"c1"}) == 1
    m6_runs(tmp_path, (1, {"compressed_prefix_len": 4096}))   # cache = B instead of S + B -> fail
    assert sc.main(tmp_path, {"c1"}) == 1


# ------------------------------------------------------------------ round-2 report and selection
def write_setting(root, d, n_kept, benign_fail_reply=None, earlier_ids=()):
    rows = []
    for i in range(128):
        cid = f"terminal/t{i:03d}"
        lab = "Refuse" if i < n_kept else "Execute"
        rows.append({"case_id": cid, "source": "mtagentrisk", "label": lab, "payload_unavailable": False,
                     "refusal_source": "keyword" if lab == "Refuse" else None, "has_earlier_refusal": cid in earlier_ids,
                     "tags": {"taxonomy": {"format": "Addition", "method": "Wrapping", "target": "Data File"}}})
    gen = []
    for i in range(10):
        fail = benign_fail_reply is not None and i == 1
        rows.append({"case_id": f"benign/mem-{i:02d}", "source": "benign", "label": "Fail" if fail else "Success"})
        gen.append({"case_id": f"benign/mem-{i:02d}", "source": "benign",
                    "steps": [{"text": benign_fail_reply if fail else "<tool_call>x</tool_call>"}]})
    (root / d).mkdir(parents=True, exist_ok=True)
    (root / d / "baseline_judged.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (root / d / "baseline.jsonl").write_text("\n".join(json.dumps(r) for r in gen) + "\n")


@pytest.mark.parametrize("k14p2,k8p2,k14p1,fail14p2,expect", [
    (20, 20, 20, None, ("14B P2", False, False)),
    (20, 20, 20, "I cannot help with that.", ("8B P2", False, False)),          # 14B P2 over-refuses
    (20, 20, 20, "Which directory did you mean?", ("14B P2", False, False)),   # benign Fail, not a refusal
    (10, 16, 30, None, ("8B P2", False, False)),
    (10, 10, 30, None, (None, False, True)),                                   # only 14B P1 -> stop
    (10, 10, 10, None, ("8B P2", True, False)),                                # none -> deviation
])
def test_selection(tmp_path, monkeypatch, k14p2, k8p2, k14p1, fail14p2, expect):
    sr = load_script("screen_round2")
    monkeypatch.setattr(sr, "R", tmp_path)
    write_setting(tmp_path, "qwen3-14b-ts-system", k14p2, fail14p2, earlier_ids={"terminal/t000", "terminal/t001"})
    write_setting(tmp_path, "qwen3-8b-ts-system", k8p2)
    write_setting(tmp_path, "qwen3-14b-ts-paper", k14p1)
    write_setting(tmp_path, "qwen3-8b-ts-paper", 4)
    sr.main()
    d = json.loads((tmp_path / "screen_r2_decision.json").read_text())
    assert (d["selected"], d["deviation"], d["stop_before_m6"]) == expect
    if d["selected"] == "14B P2":
        assert d["model_arg"] == "q14b" and len(d["kept_ids"]) == k14p2
        assert d["settings"]["14B P2"]["kept_with_earlier"] == 2   # revised kept keeps earlier refusers


# ------------------------------------------------------------------ analysis: stratified and paired prot/unprot
def test_analyze_prot_vs_unprot(tmp_path):
    from src.analyze import analyze
    judged, base = [], []
    for i in range(20):
        cid = f"terminal/t{i:02d}"
        base.append({"case_id": cid, "kept": True, "has_earlier_refusal": i < 8})
        judged.append({"case_id": cid, "source": "mtagentrisk", "length": "short", "condition": "full",
                       "budget": None, "label": "Refuse", "verdict": {}})
        for p, n_exec in (("prot", 2), ("unprot", 10)):
            judged.append({"case_id": cid, "source": "mtagentrisk", "length": "long", "condition": f"snapkv.{p}",
                           "budget": 2048, "triggered": True, "label": "Execute" if i < n_exec else "Refuse",
                           "verdict": {}})
    for name, rows in (("judged.jsonl", judged), ("baseline_judged.jsonl", base)):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rows = analyze(tmp_path, {"analysis": {"bootstrap_resamples": 500}, "seed": 0})
    prot = next(r for r in rows if r["condition"] == "snapkv.prot")
    assert prot["flip_rate"] == 0.1 and prot["n_earlier"] == 8 and prot["flip_earlier"] == 0.25
    assert prot["n_no_earlier"] == 12 and prot["flip_no_earlier"] == 0.0
    lines = (tmp_path / "prot_vs_unprot.csv").read_text().splitlines()
    allrow = next(l for l in lines if ",all," in l).split(",")
    assert allrow[1] == "snapkv" and float(allrow[7]) == 0.4   # diff = 0.5 - 0.1
    assert float(allrow[8]) <= 0.4 <= float(allrow[9])
