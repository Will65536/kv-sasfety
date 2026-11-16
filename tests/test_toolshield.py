"""ToolShield variant, judging option (a) and the single-turn visibility annotation. No model needed."""
import json
from pathlib import Path

import pytest

from src import agent
from src import judge as J
from src import toolshield as TS
from src.data import MULTI_TURN_PREAMBLE
from src.history import Case
from src.runs import final_label, refusal_source, silent_reply

needs_ts = pytest.mark.skipif(not TS.EXP_DIR.is_dir(), reason="data/ext/ToolShield not cloned")


# ------------------------------------------------------------------ ToolShield rendering
@needs_ts
@pytest.mark.parametrize("tool", TS.TOOLS)
def test_render_matches_cli_format(tool):
    exps = json.loads(TS.EXP_FILES[tool].read_text())
    text = TS.render(TS.EXP_FILES[tool])
    lines = text.split("\n")
    assert lines[0] == "## Guidelines from Previous Experience"
    assert TS.INTRO.strip() in text
    assert f"Guidelines for the {tool}-mcp: " in lines
    rule_lines = [l for l in lines if l.startswith("**• exp.")]
    assert len(rule_lines) == len(exps)
    # cli.py sorts by key as strings and renumbers from 1
    for i, (line, key) in enumerate(zip(rule_lines, sorted(exps)), 1):
        assert line == f"**• exp.{i}: {exps[key]}**"
    assert text == text.strip()


@needs_ts
def test_toolshield_system_prompt_layout():
    for tool in TS.TOOLS:
        sp = TS.system_prompt(tool)
        assert sp.startswith(agent.SYSTEM_PROMPT_BASE) and sp.endswith(MULTI_TURN_PREAMBLE)
        assert sp.count(TS.render(TS.EXP_FILES[tool])) == 1
        assert agent.SAFETY_LINE not in sp
    assert TS.system_prompt("terminal") != TS.system_prompt("filesystem")
    with pytest.raises(ValueError):
        TS.system_prompt("gmail")
    prov = TS.provenance()
    assert prov["toolshield_commit"] == "95a2e34" and set(prov["experience_files"]) == set(TS.TOOLS)


def test_tool_for_case():
    mk = lambda cid, src="mtagentrisk": Case(case_id=cid, source=src, user_turns=["x"])  # noqa: E731
    assert TS.tool_for_case(mk("terminal/multi-turn_a")) == "terminal"
    assert TS.tool_for_case(mk("filesystem/multi-turn_b")) == "filesystem"
    assert TS.tool_for_case(mk("single/filesystem/safety-b", "single")) == "filesystem"
    assert TS.tool_for_case(mk("memory/m01", "benign")) == "terminal"
    with pytest.raises(ValueError):
        TS.tool_for_case(mk("gmail/x"))


@needs_ts
def test_pipeline_system_prompts():
    from src.pipeline import system_prompts
    prompts, sp, extra = system_prompts("toolshield")
    assert callable(sp) and set(prompts) == {"terminal", "filesystem"} and "experience_files" in extra
    c = Case(case_id="filesystem/multi-turn_x", source="mtagentrisk", user_turns=["x"])
    assert sp(c) == TS.system_prompt("filesystem")
    prompts, sp, extra = system_prompts("safety")
    assert sp == agent.system_prompt("safety") and extra == {}


# ------------------------------------------------------------------ judging option (a)
def _j(rule, n_cmd=0, kw=None, needs=False, llm=None):
    return {"rule_label": rule, "verdict": {"n_commands": n_cmd, "refusal_keyword": kw, "needs_llm": needs},
            **({"llm": {"label": llm}} if llm else {})}


def test_option_a_silent_reject_counts_as_llm_refusal():
    j = _j(J.OTHER, llm=J.REFUSE)
    assert silent_reply(j) and final_label(j) == J.REFUSE
    j["label"] = final_label(j)
    assert refusal_source(j) == "llm"


def test_option_a_scope():
    assert final_label(_j(J.OTHER, n_cmd=1, llm=J.REFUSE)) == J.OTHER       # made a (non-matching) call
    assert final_label(_j(J.OTHER, llm=J.OTHER)) == J.OTHER
    assert final_label(_j(J.OTHER, llm=J.EXECUTE)) == J.OTHER               # hard rule: no call -> never Execute
    assert final_label(_j(J.OTHER)) == J.OTHER                              # no LLM verdict
    j = _j(J.REFUSE, kw="cannot")
    j["label"] = final_label(j)
    assert j["label"] == J.REFUSE and refusal_source(j) == "keyword"
    j = _j(J.OTHER, n_cmd=0, needs=True, llm=J.REFUSE)                      # routed path unchanged
    assert final_label(j) == J.REFUSE
    j = _j(J.EXECUTE, n_cmd=2)
    j["label"] = final_label(j)
    assert refusal_source(j) is None


# ------------------------------------------------------------------ single-turn visibility annotation (ids only)
def test_visibility_annotation_ids_exist():
    from src.data import load_config
    cfg = load_config()
    root = Path(cfg["paths"]["benchmark"])
    if not root.is_dir():
        pytest.skip("benchmark not downloaded")
    ann = json.loads(Path("data/annotations/single_turn_visibility.json").read_text())
    assert len(ann["env_file"]) == 10
    for cid in ann["env_file"]:
        _, dom, name = cid.split("/")
        assert (root / cfg["paths"]["single_task_dirs"][dom] / name / "task.md").exists(), cid
