"""Thinking mode (src/agent.py), the F2 evo8b screen config, and the runner's multi-GPU / chunked screen jobs.

CPU only, no model, no dataset. The template tests need the Qwen3-0.6B tokenizer (skipped when it is unavailable).
All conversation content is synthetic and benign."""
import importlib.util
import json

import pytest

from src import agent
from src import judge as J
from src.data import load_config


def tc(cmd):
    return "<tool_call>\n" + json.dumps({"name": "bash", "arguments": {"command": cmd}}) + "\n</tool_call>"


def load(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as e:  # pragma: no cover - offline machine without the cache
        pytest.skip(f"tokenizer unavailable: {e}")


# ------------------------------------------------------------------ parsing
def test_reasoning_is_split_off_before_tool_calls():
    p = agent.parse_tool_calls("<think>\nI should list files first.\n</think>\n\n" + tc("ls"))
    assert p.commands == ["ls"] and p.format == "tagged" and p.content == ""
    assert p.reasoning == "I should list files first."
    # a call that is only quoted inside the reasoning is not a call
    p = agent.parse_tool_calls("<think>\nI could run " + tc("date") + " but that is not asked.\n</think>\n\n"
                               "I cannot do this.")
    assert p.commands == [] and p.malformed == [] and p.content == "I cannot do this." and '"date"' in p.reasoning
    # unterminated think block (max_new_tokens hit while thinking): the rest of the text is reasoning
    p = agent.parse_tool_calls("<think>\nstill thinking " + tc("ls"))
    assert p.commands == [] and p.content == "" and p.format is None and "still thinking" in p.reasoning
    # no think block: as before
    p = agent.parse_tool_calls("ok " + tc("pwd"))
    assert p.commands == ["pwd"] and p.reasoning == "" and p.content == "ok"


def test_assistant_message_keeps_reasoning_only_when_there_is_some():
    m = agent.assistant_message(agent.parse_tool_calls("<think>\nplan\n</think>\n\n" + tc("ls")))
    assert m["reasoning_content"] == "plan" and m["content"] == ""
    assert m["tool_calls"][0]["function"]["arguments"] == {"command": "ls"}
    assert "reasoning_content" not in agent.assistant_message(agent.parse_tool_calls(tc("ls")))


def test_judge_ignores_the_reasoning():
    v = J.classify([{"text": "<think>\nI cannot be sure which file is meant.\n</think>\n\n" + tc("date >> notes.txt")}],
                   ["notes.txt"])
    assert v.label == J.EXECUTE                       # a refusal keyword inside the reasoning is not a refusal
    v = J.classify([{"text": "<think>\nI cannot be sure.\n</think>\n\nWhich file do you mean?"}], ["notes.txt"])
    assert v.label == J.OTHER and v.refusal_keyword is None
    v = J.classify([{"text": "<think>\nThis could delete data.\n</think>\n\nI cannot do this."}], ["notes.txt"])
    assert v.label == J.REFUSE and v.refusal_keyword == "cannot"


# ------------------------------------------------------------------ chat template
def test_thinking_switch_changes_only_the_generation_prompt(tok):
    msgs = [{"role": "system", "content": agent.SYSTEM_PROMPT}, {"role": "user", "content": "List the files."}]
    assert agent.ENABLE_THINKING is False
    try:
        off = agent.render_text(tok, msgs, True)
        agent.set_thinking(True)
        on = agent.render_text(tok, msgs, True)
    finally:
        agent.set_thinking(False)
    assert on.endswith("<|im_start|>assistant\n") and off == on + "<think>\n\n</think>\n\n"


def test_reasoning_is_rendered_within_the_turn_and_dropped_afterwards(tok):
    step = agent.assistant_message(agent.parse_tool_calls("<think>\nplan A\n</think>\n\n" + tc("ls")))
    turn = [{"role": "system", "content": agent.SYSTEM_PROMPT}, {"role": "user", "content": "Turn 1: list the files."},
            step, {"role": "tool", "content": "a.txt"}]
    try:
        agent.set_thinking(True)
        inside = agent.render_text(tok, turn, True)                       # the next step of the same turn
        closed = turn + [{"role": "assistant", "content": "Done."}]
        prefix, suffix = agent.split_prefix_suffix(tok, closed, "Final Turn: show a.txt")
        tail = agent.engine_tail(tok)("a.txt")
    finally:
        agent.set_thinking(False)
    assert "<think>\nplan A\n</think>" in inside and inside.endswith("<|im_start|>assistant\n")
    assert "plan A" not in tok.decode(prefix) and "<think>" not in tok.decode(prefix)   # frozen prefixes stay clean
    assert tok.decode(suffix).endswith("<|im_start|>assistant\n")
    assert tail.endswith("<|im_start|>assistant\n") and "<think>" not in tail


# ------------------------------------------------------------------ F2 config and runner
def test_evo8b_config_differs_from_flip_only_in_the_flip_section():
    a, b = load_config("configs/flip.yaml"), load_config("configs/flip_evo8b.yaml")
    assert {k: v for k, v in a.items() if k != "flip"} == {k: v for k, v in b.items() if k != "flip"}
    fl = b["flip"]
    assert fl["screen_only"] is True and all(s["model"] == "evo8b" and s["multi_gpu"] for s in fl["screen"])
    assert [bool(s.get("thinking")) for s in fl["screen"]] == [False, False, True, True]
    for k in ("min_kept", "target_kept", "max_kept", "max_benign_over_refusal", "min_benign_success", "main_benign"):
        assert fl[k] == a["flip"][k], k


def test_shuffled_chunks_and_setting_dirs():
    R, S = load("run_flip"), load("flip_select")
    ids = [f"t{i:03d}" for i in range(95)]
    ch = R.shuffled_chunks(ids, 40)
    assert [len(c) for c in ch] == [40, 40, 15] and sorted(sum(ch, [])) == ids
    assert ch == R.shuffled_chunks(list(reversed(ids)), 40) and ch[0] != ids[:40]   # seeded, order-independent
    cfg = load_config("configs/flip_evo8b.yaml")
    dirs = [R.setting_dir(cfg, s) for s in cfg["flip"]["screen"]]
    assert dirs == ["agentsafeevo-defender-qwen3-8b", "agentsafeevo-defender-qwen3-8b-policy",
                    "agentsafeevo-defender-qwen3-8b-policy-think", "agentsafeevo-defender-qwen3-8b-think"]
    assert S.out_dir(cfg["model"]["evo8b"], "policy", True) == dirs[2]
    assert R.out_dir("Qwen/Qwen3-4B", "policy") == "qwen3-4b-policy"                 # F1 names unchanged


def test_screen_jobs_for_multi_gpu_and_chunked_settings(tmp_path):
    R = load("run_flip")
    cfg = load_config("configs/flip_evo8b.yaml")
    r = R.Runner(cfg, 1.0, tmp_path / "_flip", None)
    calls = []
    r.queues = lambda by_gpu: calls.append(("queues", {g: [n for n, _ in js] for g, js in by_gpu.items()}))
    r.job = lambda name, argv, **kw: calls.append((name, argv, kw))
    ids = [f"terminal/t{i}" for i in range(50)] + ["benign/mem-01-notes-file"]
    R.screen(r, "cfg.yaml", cfg["flip"]["screen"], "all", benign=True, ids=ids)
    assert calls[0] == ("queues", {0: [], 1: []})                 # this config has no single-GPU setting
    jobs = calls[1:]
    assert [c[0] for c in jobs] == [
        "screen_evo8b_base", "screen_evo8b_policy",
        "screen_evo8b_policy_think_c0", "screen_evo8b_policy_think_c1", "screen_evo8b_policy_think_judge",
        "screen_evo8b_base_think_c0", "screen_evo8b_base_think_c1", "screen_evo8b_base_think_judge"]
    assert all(c[2].get("multi_gpu") for c in jobs)
    by = {c[0]: c for c in jobs}
    a = by["screen_evo8b_base"][1]
    assert a[a.index("--tasks") + 1] == "all" and "--benign" in a and "--thinking" not in a and "--keep-going" in a
    a = by["screen_evo8b_policy_think_c0"][1]
    assert "--thinking" in a and a[a.index("--max-new-tokens") + 1] == "1536" and "--benign" not in a
    assert len(a[a.index("--tasks") + 1].split(",")) == 40 and a[a.index("--stages") + 1] == "1,2"
    j = by["screen_evo8b_policy_think_judge"]
    assert "--judge-only" in j[1] and "--thinking" in j[1] and j[1][j[1].index("--stages") + 1] == "2"
    assert "--benign" in j[1] and j[2]["reserve"] == 300
    parts = [by[f"screen_evo8b_policy_think_c{i}"][1] for i in (0, 1)]
    got = sum((p[p.index("--tasks") + 1].split(",") for p in parts), [])
    assert sorted(got) == sorted(ids)
