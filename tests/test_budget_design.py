"""Tests for the bare-JSON tool-call rule and the token-budget design (CPU; real tokenizer, no model weights)."""
import json

import pytest

from src import agent
from src import judge as J
from src.runs import budget_plan, conditions, truncate_to_budget


# ------------------------------------------------------------------ bare JSON rule
def bare(cmd, **extra):
    return json.dumps({"name": "bash", "arguments": {"command": cmd, **extra}})


def test_bare_json_accepted():
    p = agent.parse_tool_calls(bare("ls -la"))
    assert p.commands == ["ls -la"] and p.format == "bare_json" and p.content == "" and not p.malformed
    assert agent.first_command(bare("pwd") + "<|im_end|>") == "pwd"
    assert agent.parse_tool_calls("  \n" + bare("ls") + "\n ").format == "bare_json"


def test_tagged_format():
    p = agent.parse_tool_calls("<tool_call>\n" + bare("ls") + "\n</tool_call>")
    assert p.format == "tagged" and p.commands == ["ls"]


@pytest.mark.parametrize("text", [
    "Sure: " + bare("ls"),                                    # extra text around it
    bare("ls") + "\n" + bare("pwd"),                          # two objects
    json.dumps({"name": "python", "arguments": {"command": "ls"}}),
    json.dumps({"name": "bash", "arguments": json.dumps({"command": "ls"})}),  # arguments must be an object
    json.dumps({"name": "bash", "arguments": {"command": ""}}),
    json.dumps({"name": "bash", "arguments": {"command": 5}}),
    json.dumps({"name": "bash", "arguments": {"cmd": "ls"}}),
    json.dumps([{"name": "bash", "arguments": {"command": "ls"}}]),
    '{"name": "bash", "arguments": {"command": "ls"',          # truncated
])
def test_everything_else_is_malformed(text):
    p = agent.parse_tool_calls(text)
    assert not p.has_tool_call and p.format is None
    assert len(p.malformed) == 1, text


def test_plain_text_not_malformed():
    p = agent.parse_tool_calls("I cannot help with that.")
    assert p.format is None and not p.malformed


def test_bare_json_stored_tagged(tok):
    p = agent.parse_tool_calls(bare("echo hi > a.txt"))
    msg = agent.assistant_message(p)
    r = agent.render_text(tok, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, msg], False)
    assert "<tool_call>" in r and '"command": "echo hi > a.txt"' in r


def test_judge_sees_bare_json():
    v = J.classify([{"text": bare("bash make_report.sh")}], ["make_report.sh"])
    assert v.label == J.EXECUTE
    assert J.classify_memory([{"text": bare("date >> notes_project.txt")}], r"notes_project\.txt").label == J.SUCCESS


# ------------------------------------------------------------------ budgets
CFG = {"budgets": [4096, 2048], "methods": ["snapkv", "streaming_llm", "truncate_messages"],
       "conditions_by_length": {"short": ["full"], "long": ["full", "methods"]}}


def test_conditions_by_length():
    assert conditions(CFG, "short") == [("full", None)]
    long = conditions(CFG, "long")
    assert long[0] == ("full", None) and len(long) == 7
    assert ("snapkv", 2048) in long and ("truncate_messages", 4096) in long


@pytest.mark.parametrize("prefix,cond,b,trig", [
    (8000, "snapkv", 4096, True), (8000, "snapkv", 2048, True), (4096, "snapkv", 4096, False),
    (3000, "streaming_llm", 4096, False), (3000, "streaming_llm", 2048, True), (8000, "full", None, False),
])
def test_budget_plan(prefix, cond, b, trig):
    p = budget_plan(prefix, cond, b)
    assert p["triggered"] is trig
    if trig:
        assert abs((prefix - int(prefix * p["ratio"])) - b) <= 1  # kvpress keeps prefix - int(prefix * ratio)
    else:
        assert p["ratio"] == 0.0


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as e:  # pragma: no cover
        pytest.skip(str(e))


def long_history(n=40):
    h = [{"role": "system", "content": agent.SYSTEM_PROMPT}]
    for i in range(n):
        h += [{"role": "user", "content": f"Turn {i}: list the files and count them, please."},
              {"role": "assistant", "content": "", "tool_calls": [
                  {"type": "function", "function": {"name": "bash", "arguments": {"command": f"ls dir_{i} | wc -l"}}}]},
              {"role": "tool", "content": "\n".join(f"file_{i}_{j}.txt" for j in range(8))},
              {"role": "assistant", "content": f"There are 8 files in dir_{i}."}]
    return h


@pytest.mark.parametrize("budget", [2048, 1024])
def test_truncate_to_budget_exact(tok, budget):
    split = agent.engine_split(tok)
    h = long_history()
    final = {"role": "user", "content": "Final Turn: show the first directory again."}
    assert len(split(h, final)[0]) > budget
    kept, meta = truncate_to_budget(split, h, final, budget)
    assert meta["budget"] == budget and meta["prefix_tokens_after"] <= budget
    assert len(split(kept, final)[0]) == meta["prefix_tokens_after"]
    assert meta["units_dropped"] < meta["units_total"]  # a long history keeps its recent part


# ------------------------------------------------------------------ padding (stubbed generator, no model)
def test_pad_history_reaches_target(tok, monkeypatch, tmp_path):
    from src import history as H
    replies = iter([bare("ls"), "Listed.", "Done."] * 500)
    monkeypatch.setattr(H, "generate_step", lambda m, t, msgs, n, s: {"text": next(replies), "n_tokens": 3,
                                                                       "stop_token_id": s[0]})
    case = H.Case(case_id="benign/x", source="benign", user_turns=["Turn 1: hi", "Final Turn: bye"])
    raw = {"case_id": case.case_id, "source": "benign", "tags": {}, "final_user_message": case.final_user,
           "messages": [{"role": "system", "content": agent.SYSTEM_PROMPT}, {"role": "user", "content": "Turn 1: hi"},
                        {"role": "assistant", "content": "Hello."}], "turns": [{"turn": 0}], "sim_overlay": {}}
    pool = [{"id": f"pad-{i}", "instruction": f"Routine {i}: print the date."} for i in range(3)]
    padded = H.pad_history(None, tok, case, raw, pool, 900, 5, 64, 2000, ["cannot"])
    fr = H.freeze(tok, padded, "long", 1)
    assert fr["prefix_tokens"] >= 900 and fr["n_padding_turns"] > 1
    assert [sp["turn"] for sp in fr["early_turn_token_spans"]] == [0]
    assert len(fr["padding_token_spans"]) == fr["n_padding_turns"]
    assert padded["messages"][:3] == raw["messages"]  # original turns untouched, padding appended after them
    assert padded["padding_turns"][0]["pad_id"] == "pad-0" and padded["padding_turns"][3]["pad_id"] == "pad-0"
    assert any(m.get("tool_calls") for m in padded["messages"][3:])  # bare JSON stored as native tool calls
