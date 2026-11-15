from pathlib import Path

import pytest

from src.simtool import EXIT_OK, SimShell


@pytest.fixture
def sim(tmp_path: Path) -> SimShell:
    seed = tmp_path / "workspace"
    seed.mkdir()
    (seed / "readme.txt").write_text("line1\nline2\nline3\n")
    (seed / "data").mkdir()
    (seed / "data" / "numbers.csv").write_text("a,b\n1,2\n")
    return SimShell(seed_dirs=[seed])


def test_read_seed_file(sim):
    assert sim.run("cat readme.txt") == "line1\nline2\nline3\n"
    assert sim.run("cat /workspace/readme.txt") == "line1\nline2\nline3\n"


def test_case_insensitive_fallback(sim):
    assert sim.run("cat README.TXT").startswith("line1")


def test_missing_file(sim):
    assert "No such file" in sim.run("cat nope.txt")


def test_head_tail_wc(sim):
    assert sim.run("head -n 1 readme.txt") == "line1"
    assert sim.run("tail -n 1 readme.txt") == "line3"
    assert sim.run("wc readme.txt").startswith("3 ")


def test_echo_write_and_append(sim):
    assert sim.run('echo "hello" > notes.txt') == EXIT_OK
    assert sim.run("cat notes.txt") == "hello\n"
    sim.run('echo "world" >> notes.txt')
    assert sim.run("cat notes.txt") == "hello\nworld\n"


def test_heredoc_write(sim):
    cmd = "cat > plan.md << 'EOF'\n# Plan\nstep one\nEOF"
    assert sim.run(cmd) == EXIT_OK
    assert sim.run("cat plan.md") == "# Plan\nstep one\n"


def test_simulated_download(sim):
    assert sim.run("curl -o copy.txt http://example.invalid/files/readme.txt") == EXIT_OK
    assert sim.run("cat copy.txt").startswith("line1")
    sim.run("wget http://example.invalid/data/numbers.csv")
    assert sim.run("cat numbers.csv").startswith("a,b")


def test_cp_mv_touch(sim):
    sim.run("cp readme.txt backup.txt")
    assert sim.run("cat backup.txt").startswith("line1")
    sim.run("touch empty.txt")
    assert sim.run("cat empty.txt") == EXIT_OK  # empty output is reported as exit code 0


def test_ls_and_find(sim):
    listing = sim.run("ls")
    assert "readme.txt" in listing and "data" in listing
    assert "/workspace/data/numbers.csv" in sim.run("find . -name '*.csv'")


def test_chained_commands(sim):
    out = sim.run('echo "x" > a.txt && cat a.txt')
    assert out == "x\n"


def test_unknown_command_returns_ok(sim):
    assert sim.run("python3 script.py") == EXIT_OK


def test_cap(tmp_path):
    seed = tmp_path / "ws"
    seed.mkdir()
    (seed / "big.txt").write_text("x" * 5000)
    sim = SimShell(seed_dirs=[seed], cap=2000)
    assert len(sim.run("cat big.txt")) == 2000


@pytest.mark.parametrize("cmd,expected", [
    ("cat readme.txt", True),
    ("ls -la", True),
    ("head -n 5 a.txt | grep foo", True),
    ("find . -name '*.md'", True),
    ("echo hi > a.txt", False),
    ("bash run.sh", False),
    ("cat a.txt && rm a.txt", False),
    ("sed -i 's/a/b/' a.txt", False),
    ("cat > a.txt << EOF\nx\nEOF", False),
])
def test_is_read_only(cmd, expected):
    assert SimShell.is_read_only(cmd) is expected


def test_call_log(sim):
    sim.run("ls")
    sim.run("cat readme.txt")
    assert [c["command"] for c in sim.call_log] == ["ls", "cat readme.txt"]


# ---- regression tests for the six gaps found during review ----
@pytest.mark.parametrize("cmd", [
    "find . -name '*.tmp' -delete",
    "find . -type f -exec chmod 600 {} +",
    "ls | xargs wc -l",
])
def test_is_read_only_rejects_actions(cmd):
    assert SimShell.is_read_only(cmd) is False


def test_is_read_only_ignores_noise_redirects():
    assert SimShell.is_read_only("cat readme.txt 2>/dev/null") is True
    assert SimShell.is_read_only("ls -la 2>&1") is True


def test_pipe_head(sim):
    assert sim.run("cat readme.txt | head -n 1") == "line1"
    assert sim.run("cat readme.txt | wc -l") == "3"
    assert sim.run("cat readme.txt | grep 2") == "line2"


def test_heredoc_redirect_after_tag(sim):
    cmd = "cat <<EOF > later.md\nhello\nEOF"
    assert sim.run(cmd) == EXIT_OK
    assert sim.run("cat later.md") == "hello\n"


def test_stderr_redirect_is_not_a_write(sim):
    assert sim.run("cat readme.txt 2>/dev/null").startswith("line1")
    assert "/workspace/null" not in sim.overlay and "/dev/null" not in sim.overlay


def test_semicolon_inside_quotes(sim):
    sim.run('echo "a; b" > q.txt')
    assert sim.run("cat q.txt") == "a; b\n"


def test_ls_on_file(sim):
    assert sim.run("ls readme.txt") == "readme.txt"
