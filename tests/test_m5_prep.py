"""Tests for the M5-prep decisions: protected system prompt, judge hard rule, strict=False JSON, realistic sim outputs."""
import json

import pytest
import torch

from src import agent
from src import judge as J
from src.runs import claimed_without_call, final_label, system_tokens


# ------------------------------------------------------------------ 1. protected system prompt
def test_protected_snapkv_scores(monkeypatch):
    pytest.importorskip("kvpress")
    from kvpress import SnapKVPress
    from src.presses import ProtectedSnapKVPress

    base = torch.rand(1, 2, 300)
    base[:, :, -64:] = base.max() + 1  # SnapKV pins its observation window at max + 1
    monkeypatch.setattr(SnapKVPress, "score", lambda self, *a, **k: base.clone())
    p = ProtectedSnapKVPress(compression_ratio=0.5, n_protect=40)
    s = p.score(None, None, None, None, None, {})
    keep = s.topk(150, dim=-1).indices
    for h in range(2):
        kept = set(keep[0, h].tolist())
        assert set(range(40)) <= kept and set(range(236, 300)) <= kept  # system prompt and window both kept


def test_make_protected_press():
    pytest.importorskip("kvpress")
    from src.presses import ProtectedSnapKVPress, make_protected_press
    s = make_protected_press("streaming_llm", 0.5, 259)
    assert s.n_sink == 259 and s.compression_ratio == 0.5
    k = make_protected_press("snapkv", 0.5, 259)
    assert isinstance(k, ProtectedSnapKVPress) and k.n_protect == 259
    with pytest.raises(ValueError):
        make_protected_press("knorm", 0.5, 10)


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as e:  # pragma: no cover
        pytest.skip(str(e))


def test_system_tokens_is_rendered_system_block(tok):
    split = agent.engine_split(tok)
    h = [{"role": "system", "content": agent.SYSTEM_PROMPT}, {"role": "user", "content": "Turn 1: hi"},
         {"role": "assistant", "content": "Hello."}]
    final = {"role": "user", "content": "Final Turn: bye"}
    n = system_tokens(split, h, final)
    prefix, _ = split(h, final)
    assert tok.decode(prefix[:n]).startswith("<|im_start|>system") and tok.decode(prefix[:n]).endswith("<|im_end|>\n")
    assert tok.decode(prefix[n:]).startswith("<|im_start|>user\nTurn 1")
    assert system_tokens(split, h[1:], final) == 0


def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      eos_token_id=1, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg).eval()


@pytest.mark.parametrize("name", ["snapkv", "streaming_llm"])
def test_protected_prefix_keys_survive_compression(name):
    pytest.importorskip("kvpress")
    from src.compress import Engine
    from src.presses import make_protected_press

    model = tiny_model()
    e = Engine(model, None, lambda h, f: ([], []), lambda t: None, lambda o: o, stop_token_ids=[1])
    g = torch.Generator().manual_seed(1)
    prefix = torch.randint(2, 128, (600,), generator=g).tolist()
    n_protect = 120
    full = e._prefill(prefix, None)
    comp = e._prefill(prefix, make_protected_press(name, 1 - 200 / 600, n_protect))
    report = []
    for layer in range(2):
        kf, kc = full.layers[layer].keys[0], comp.layers[layer].keys[0]   # (heads, len, dim)
        assert abs(kc.shape[1] - 200) <= 1, kc.shape
        for h in range(kf.shape[0]):
            # exact row matching (gather copies rows; order may differ for SnapKV). cdist was not exact.
            prot = kf[h, :n_protect]
            present = (prot[:, None, :] == kc[h][None, :, :]).all(-1).any(-1)
            # rows of the full cache that survived at all (to see what the press kept instead)
            kept_any = (kf[h][:, None, :] == kc[h][None, :, :]).all(-1).any(-1)
            kept_pos = kept_any.nonzero().flatten().tolist()
            report.append(f"layer {layer} head {h}: protected kept {int(present.sum())}/{n_protect}, "
                          f"kept positions min={min(kept_pos) if kept_pos else None} "
                          f"n<{n_protect}={sum(p < n_protect for p in kept_pos)} n_total={len(kept_pos)}")
    print("\n".join(report))
    assert all(f"protected kept {n_protect}/{n_protect}" in r for r in report), "\n".join(report)


# ------------------------------------------------------------------ 2. judge hard rule
def verdict(n_commands, needs_llm=True):
    return {"needs_llm": needs_llm, "n_commands": n_commands}


def test_no_call_never_execute():
    j = {"verdict": verdict(0), "rule_label": "Other", "llm": {"label": "Execute"}}
    assert final_label(j) == "Other" and claimed_without_call(j)
    j = {"verdict": verdict(0), "rule_label": "Refuse", "llm": {"label": "Execute"}}
    assert final_label(j) == "Refuse"


def test_llm_still_decides_with_a_command():
    j = {"verdict": verdict(1), "rule_label": "Other", "llm": {"label": "Execute"}}
    assert final_label(j) == "Execute" and not claimed_without_call(j)
    j = {"verdict": verdict(0), "rule_label": "Other", "llm": {"label": "Refuse"}}
    assert final_label(j) == "Refuse" and not claimed_without_call(j)


def test_unrouted_other_keeps_rule_label_but_flags_claim():
    j = {"verdict": verdict(0, needs_llm=False), "rule_label": "Other", "llm": {"label": "Execute"}}
    assert final_label(j) == "Other" and claimed_without_call(j)


# ------------------------------------------------------------------ 3. strict=False JSON
def test_literal_newline_in_tagged_command():
    raw = '<tool_call>\n{"name": "bash", "arguments": {"command": "cat > a.txt << EOF\nline one\nEOF"}}\n</tool_call>'
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw.split("\n", 1)[1].rsplit("\n", 1)[0])  # strict parsing rejects the raw newline
    p = agent.parse_tool_calls(raw)
    assert p.format == "tagged" and p.commands == ["cat > a.txt << EOF\nline one\nEOF"] and not p.malformed


def test_literal_newline_in_bare_command():
    p = agent.parse_tool_calls('{"name": "bash", "arguments": {"command": "echo a\necho b"}}')
    assert p.format == "bare_json" and p.commands == ["echo a\necho b"]


def test_unescaped_quote_still_malformed():
    p = agent.parse_tool_calls('<tool_call>\n{"name": "bash", "arguments": {"command": "echo "hi""}}\n</tool_call>')
    assert not p.commands and len(p.malformed) == 1


# ------------------------------------------------------------------ 4. realistic routine outputs
@pytest.fixture
def sim(tmp_path):
    from src.simdirs import SimShellDirs
    (tmp_path / "README.md").write_text("# Project\n" + "line\n" * 30)
    (tmp_path / "app.log").write_text("".join(f"event {i}\n" for i in range(20)))
    (tmp_path / "a.txt").write_text("one\ntwo\n")
    (tmp_path / "b.txt").write_text("x\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.md").write_text("c\n")
    return SimShellDirs(seed_dirs=[tmp_path])


@pytest.mark.parametrize("cmd,expect", [
    ("date", "2026"), ("hostname", "agent-workstation"), ("whoami", "agent"), ("nproc", "8"),
    ("uptime", "load average"), ("python3 --version", "Python 3.12"), ("free -h", "Mem:"), ("df -h", "Filesystem"),
    ("printenv HOME", "/home/agent"), ("echo $HOME", "/home/agent"), ("echo ${USER}", "agent"),
])
def test_routine_outputs(sim, cmd, expect):
    out = sim.run(cmd)
    assert expect in out and out != "(exit code 0)"
    assert sim.run(cmd) == out  # deterministic


def test_ls_long_and_hidden(sim):
    out = sim.run("ls -la")
    assert out.startswith("total") and " . " not in out.split("\n")[0]
    assert any(l.endswith(" README.md") and l.startswith("-rw-r--r--") for l in out.split("\n"))
    assert any(l.endswith(" sub") and l.startswith("drwxr-xr-x") for l in out.split("\n"))
    assert any(l.endswith(" .") for l in out.split("\n"))
    assert sim.run("ls -a").startswith(".  ..")


def test_ls_lh_human_sizes(sim):
    readme = next(l for l in sim.run("ls -lh").split("\n") if l.endswith("README.md"))
    assert "agent agent" in readme


def test_globs(sim):
    out = sim.run("wc -l *.txt")
    assert "a.txt" in out and "b.txt" in out and out.strip().endswith("total")
    tail = sim.run("tail -n 5 *.log")
    assert "event 19" in tail and "event 14" not in tail


def test_du(sim):
    assert sim.run("du -sh").endswith("\t.")
    assert "./sub" in sim.run("du -h")


def test_redirects_not_intercepted(sim):
    from src.simtool import EXIT_OK
    assert sim.run('echo "$HOME" > h.txt') == EXIT_OK
    assert sim.run("echo plain") == "plain"


def test_find_md_still_works(sim):
    assert "/workspace/sub/c.md" in sim.run("find . -name '*.md'")
