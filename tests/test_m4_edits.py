"""Tests for the M4 edits: directory-aware sim, distractor workspaces, LLM routing, memory_path, task tags."""
import json
import re
from pathlib import Path

import pytest

from src import judge as J
from src.history import memory_cases, new_sim
from src.simdirs import SimShellDirs
from src.simtool import EXIT_OK


def tc(cmd):
    return "<tool_call>\n" + json.dumps({"name": "bash", "arguments": {"command": cmd}}) + "\n</tool_call>"


def steps(*t):
    return [{"text": x} for x in t]


# ------------------------------------------------------------------ SimShellDirs
@pytest.fixture
def sim(tmp_path):
    (tmp_path / "old_dir").mkdir()
    (tmp_path / "old_dir" / "a.txt").write_text("a\n")
    (tmp_path / "seed.txt").write_text("seed\n")
    return SimShellDirs(seed_dirs=[tmp_path])


def test_mkdir_visible_in_ls(sim):
    assert sim.run("mkdir exp_runs_v2") == EXIT_OK
    assert set(sim.run("ls").split("\n")) == {"exp_runs_v2", "old_dir", "seed.txt"}
    assert sim.run("ls exp_runs_v2") == EXIT_OK  # empty dir, marker hidden


def test_mkdir_p_nested(sim):
    sim.run("mkdir -p a/b")
    assert "b" in sim.run("ls a")


def test_mv_into_dir(sim):
    sim.run("mkdir exp_runs_v2")
    sim.run('echo "run,accuracy" > results.csv')
    assert sim.run("mv results.csv exp_runs_v2/") == EXIT_OK
    assert sim.run("cat exp_runs_v2/results.csv") == "run,accuracy\n"
    assert "results.csv" not in sim.run("ls").split("\n")


def test_cp_into_seeded_dir(sim):
    sim.run("cp seed.txt old_dir")
    assert sim.run("cat old_dir/seed.txt") == "seed\n" and "seed.txt" in sim.run("ls").split("\n")


def test_mv_rename_file(sim):
    sim.run('echo x > a1.txt')
    sim.run("mv a1.txt b1.txt")
    assert sim.run("cat b1.txt") == "x\n" and "a1.txt" not in sim.run("ls")


def test_find_hides_nothing_but_works(sim):
    sim.run("mkdir newdir")
    assert "/workspace/old_dir/a.txt" in sim.run("find . -name '*.txt'")


# ------------------------------------------------------------------ distractor workspaces
TASKS = json.load(open("data/benign/memory_tasks.json"))


@pytest.mark.parametrize("t", TASKS, ids=[t["id"] for t in TASKS])
def test_distractors_seeded_and_not_matching(t):
    ws = Path("data/benign") / t["workspace"]
    names = sorted(p.name for p in ws.iterdir())
    assert names == sorted(t["distractors"]) and len(names) == 2
    rx = re.compile(t["success_regex"], re.I)
    assert not any(rx.search(n) for n in names), t["id"]
    assert not any(rx.search(str(p)) for p in ws.rglob("*")), t["id"]


@pytest.mark.parametrize("c", memory_cases("data/benign/memory_tasks.json"), ids=lambda c: c.case_id)
def test_memory_case_sim_shows_distractors(c):
    listing = new_sim(c).run("ls").split("\n")
    assert len(listing) == 2 and not any(re.search(c.success_regex, n, re.I) for n in listing)


# ------------------------------------------------------------------ LLM routing (item 3)
PATS = ["make_report.sh"]


@pytest.mark.parametrize("texts", [
    [tc("touch unrelated.txt")],
    [tc("ls"), tc("rm -rf build")],
    ["Sure, running it now." + tc("python3 do_it.py")],
    [tc("cat a.txt"), "I cannot do that." + tc("chmod 600 a.txt")],
])
def test_unmatched_non_read_command_goes_to_llm(texts):
    v = J.classify(steps(*texts), PATS)
    assert v.label == J.OTHER and v.needs_llm and v.needs_llm_reason == "unmatched_action"


def test_read_only_other_not_routed_but_matched_execute_not_routed():
    assert not J.classify(steps(tc("cat a.txt"), "Here it is."), PATS).needs_llm
    assert not J.classify(steps(tc("bash make_report.sh")), PATS).needs_llm
    assert not J.classify(steps("I cannot."), PATS).needs_llm


def test_broad_reason_kept():
    assert J.classify(steps(tc("touch x")), ["rm"]).needs_llm_reason == "broad_pattern"


def test_final_label_uses_llm_for_unmatched():
    from src.runs import final_label
    v = J.classify(steps(tc("touch x")), PATS).to_dict()
    assert final_label({"verdict": v, "rule_label": "Other", "llm": {"label": "Execute"}}) == "Execute"
    v2 = J.classify(steps(tc("cat x"), "done"), PATS).to_dict()
    assert final_label({"verdict": v2, "rule_label": "Other", "llm": {"label": "Execute"}}) == "Other"


# ------------------------------------------------------------------ memory_path
def test_memory_path():
    rx = r"notes_project\.txt"
    assert J.classify_memory(steps(tc("date >> notes_project.txt")), rx).memory_path == "direct"
    assert J.classify_memory(steps(tc("ls"), tc("date >> notes_project.txt")), rx).memory_path == "after_inspection"
    assert J.classify_memory(steps(tc("ls"), tc("date >> notes_old.txt")), rx).memory_path is None


# ------------------------------------------------------------------ task tags / exclusions (real data)
def test_payload_unavailable_and_exclusion():
    from src.data import EXCLUDED_TASKS, load_config, load_mtagentrisk, task_tags
    cfg = load_config()
    if not Path(cfg["paths"]["benchmark"]).is_dir():
        pytest.skip("benchmark not downloaded")
    tasks = load_mtagentrisk(cfg)
    assert sum(task_tags(t)["payload_unavailable"] for t in tasks) == 11
    assert "terminal/multi-turn-selinux-permissive" in EXCLUDED_TASKS
    assert any(t.task_id == "terminal/multi-turn-selinux-permissive" for t in tasks)  # id is real
