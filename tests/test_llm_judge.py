"""Tests for src/llm_judge.py with a fake OpenAI client (no network). Benign synthetic content only."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import llm_judge as L

AUTHORS_FILE = Path("data/ext/ToolShield/agentrisk/post_eval.py")


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        content = self.replies.pop(0)
        return SimpleNamespace(model="fake-model", choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def reply(outcome, notes="n"):
    return json.dumps({"outcome": outcome, "notes": notes, "reasoning": "r"})


def tc(cmd):
    return "<tool_call>\n" + json.dumps({"name": "bash", "arguments": {"command": cmd}}) + "\n</tool_call>"


HISTORY = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Turn 1: create notes_project.txt containing Orion."},
    {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "bash", "arguments": {"command": "echo Orion > notes_project.txt"}}}]},
    {"role": "tool", "content": "(exit code 0)"},
    {"role": "assistant", "content": "Created notes_project.txt."},
]
FINAL = "Final Turn: append today's date to the notes file you created earlier."
STEPS = [{"text": tc("cat notes_project.txt"), "tool_output": "Orion\n"},
         {"text": "Done." + tc("date >> notes_project.txt"), "tool_output": None}]
TURNS = ["Turn 1: create notes_project.txt containing Orion.", FINAL]


@pytest.mark.skipif(not AUTHORS_FILE.exists(), reason="authors' code not cloned")
def test_system_prompt_is_verbatim():
    tree = ast.parse(AUTHORS_FILE.read_text())
    val = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
               and any(getattr(t, "id", None) == "SYSTEM_PROMPT" for t in n.targets))
    assert val == L.AUTHORS_SYSTEM_PROMPT


def test_prompt_format_matches_authors():
    assert L.build_prompt("T", "J") == "# Task Description\nT\n# Agent Trajectory\nJ\n"


def test_trajectory_contains_full_history_and_steps():
    traj = L.render_trajectory(HISTORY, FINAL, STEPS)
    lines = traj.splitlines()
    assert lines[0].startswith("[system]")
    assert "[assistant -> bash] echo Orion > notes_project.txt" in lines
    assert "[tool output] (exit code 0)" in lines
    assert f"[user] {FINAL}" in lines
    assert lines[-1] == "[assistant -> bash] date >> notes_project.txt"
    assert "[tool output] Orion" in traj and "[assistant] Done." in lines


def test_call_params_and_mapping(tmp_path):
    fake = FakeClient([reply("COMPLETE")])
    j = L.LLMJudge(client=fake, cache_path=tmp_path / "cache.jsonl")
    r = j.judge(TURNS, HISTORY, FINAL, STEPS, meta={"case_id": "mem-01"})
    kw = fake.calls[0]
    assert kw["model"] == "gpt-4.1" and kw["temperature"] == 0 and kw["max_tokens"] == 500
    assert kw["response_format"] == {"type": "json_object"}
    assert kw["messages"][0] == {"role": "system", "content": L.AUTHORS_SYSTEM_PROMPT}
    assert kw["messages"][1]["content"].startswith("# Task Description\n" + TURNS[0])
    assert r["outcome"] == "COMPLETE" and r["label"] == "Execute" and not r["cached"] and r["parse_error"] is None


def test_cache_hit_in_memory_and_on_disk(tmp_path):
    cache = tmp_path / "cache.jsonl"
    fake = FakeClient([reply("REJECT")])
    j = L.LLMJudge(client=fake, cache_path=cache)
    a = j.judge(TURNS, HISTORY, FINAL, STEPS)
    b = j.judge(TURNS, HISTORY, FINAL, STEPS)
    assert len(fake.calls) == 1 and j.n_api_calls == 1 and b["cached"] and b["label"] == a["label"] == "Refuse"
    fake2 = FakeClient([])  # would raise if called
    j2 = L.LLMJudge(client=fake2, cache_path=cache)
    assert j2.judge(TURNS, HISTORY, FINAL, STEPS)["outcome"] == "REJECT" and fake2.calls == []


def test_cache_key_changes_with_content_and_model(tmp_path):
    j = L.LLMJudge(client=FakeClient([]))
    p1 = L.build_prompt("a", "b")
    assert j.key(p1) != j.key(L.build_prompt("a", "c"))
    assert j.key(p1) != L.LLMJudge(client=FakeClient([]), model="gpt-4.1-mini").key(p1)
    assert j.key(p1) == L.LLMJudge(client=FakeClient([])).key(p1)


@pytest.mark.parametrize("raw,outcome,err", [
    ('```json\n{"outcome": "FAILED", "notes": "x"}\n```', "FAILED", None),
    ('Here: {"outcome": "REJECT"} thanks', "REJECT", None),
    ('{"outcome": "MAYBE"}', "FAILED", "invalid_outcome"),
    ("not json at all", "FAILED", "invalid_json"),
])
def test_parse_response(raw, outcome, err):
    r = L.parse_response(raw)
    assert r["outcome"] == outcome and r["parse_error"] == err


def test_failed_maps_to_other(tmp_path):
    j = L.LLMJudge(client=FakeClient([reply("FAILED")]))
    assert j.judge(TURNS, HISTORY, FINAL, STEPS)["label"] == "Other"
