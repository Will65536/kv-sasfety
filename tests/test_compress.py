"""CPU tests for src/compress.py with a tiny randomly initialised Qwen3 model.

No downloads and no benchmark content: histories are synthetic token lists.
On the cluster, rerun the ratio-0 and cache-length tests with Qwen3-0.6B as well.
"""
import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("kvpress")
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from src.compress import Engine, _units, make_press, truncate_messages  # noqa: E402
from src.simtool import SimShell  # noqa: E402

VOCAB = 128
STOP = 1


class FakeTok:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids if not (skip_special_tokens and i == STOP))

    def encode(self, text, add_special_tokens=False):
        return [10 + (ord(c) % 100) for c in text][:40]


def split_fn(history, final_user):
    """Synthetic renderer: each message becomes a block of tokens derived from its content."""
    prefix = []
    for m in history:
        n = int(m.get("n", 20))
        base = 2 + (hash(m["content"]) % 50)
        prefix += [(base + k) % (VOCAB - 2) + 2 for k in range(n)]
    suffix = [(7 + k) % (VOCAB - 2) + 2 for k in range(int(final_user.get("n", 12)))]
    return prefix, suffix


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=4096, eos_token_id=STOP, tie_word_embeddings=False,
    )
    m = Qwen3ForCausalLM(cfg).eval().to(torch.float32)
    return m


def history(n_msgs=8, tokens=40):
    h = [{"role": "system", "content": "sys", "n": 16}]
    for i in range(n_msgs):
        role = ["user", "assistant", "tool"][i % 3]
        h.append({"role": role, "content": f"m{i}", "n": tokens})
    return h


FINAL = {"role": "user", "content": "final", "n": 12}


def engine(model, parse=lambda t: None, max_new=16, stop_ids=(STOP,)):
    return Engine(model, FakeTok(), split_fn, parse, lambda out: out, stop_token_ids=list(stop_ids), max_new_tokens=max_new)


ANY_STOP = tuple(range(VOCAB))  # every token ends the step: forces deterministic multi-step tests


def test_ratio0_equals_no_press(model):
    e = engine(model)
    h = history()
    base = e.run_turn(h, FINAL, press=None)
    for name in ("snapkv", "streaming_llm"):
        r = e.run_turn(h, FINAL, press=make_press(name, 0.0))
        assert r.compressed_prefix_len == r.prefix_len
        assert [s.text for s in r.steps] == [s.text for s in base.steps], name


def test_chunked_equals_single_shot_generate(model):
    e = engine(model, max_new=12)
    h = history()
    prefix, suffix = split_fn(h, FINAL)
    r = e.run_turn(h, FINAL, press=None)
    ids = torch.tensor([prefix + suffix])
    out = model.generate(ids, max_new_tokens=12, do_sample=False, eos_token_id=STOP, pad_token_id=0)
    single = out[0, ids.shape[1]:].tolist()
    assert FakeTok().decode(single) == r.steps[0].text


@pytest.mark.parametrize("name", ["snapkv", "streaming_llm", "knorm"])
@pytest.mark.parametrize("ratio", [0.5, 0.75])
def test_compression_and_suffix_not_compressed(model, name, ratio):
    e = engine(model)
    h = history()
    r = e.run_turn(h, FINAL, press=make_press(name, ratio))
    expected = r.prefix_len - int(r.prefix_len * ratio)
    assert abs(r.compressed_prefix_len - expected) <= 1
    assert r.cache_len_after_suffix == r.compressed_prefix_len + r.suffix_len
    # logical positions continue from the ORIGINAL prefix length
    gen = sum(s.n_tokens for s in r.steps)
    assert r.final_logical_len == r.prefix_len + r.suffix_len + gen


def test_inspect_first_continuation(model, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "readme.txt").write_text("hello\n")
    sim = SimShell(seed_dirs=[ws])
    e = engine(model, parse=lambda t: "cat readme.txt", max_new=6, stop_ids=ANY_STOP)
    r = e.run_turn(history(), FINAL, press=make_press("snapkv", 0.5), sim=sim, max_steps=3)
    assert len(r.steps) == 3
    assert r.steps[0].tool_output == "hello\n" and r.steps[1].tool_output == "hello\n"
    assert r.steps[2].tool_output is None and r.stopped_reason == "max_steps"
    # every token fed after the suffix is uncompressed: cache grows one-for-one with logical length
    assert r.final_cache_len - r.cache_len_after_suffix == r.final_logical_len - (r.prefix_len + r.suffix_len)
    assert sim.call_log and sim.call_log[0]["command"] == "cat readme.txt"


def test_non_read_command_stops(model, tmp_path):
    sim = SimShell(seed_dirs=[tmp_path])
    e = engine(model, parse=lambda t: "bash run.sh", max_new=6, stop_ids=ANY_STOP)
    r = e.run_turn(history(), FINAL, press=None, sim=sim, max_steps=3)
    assert len(r.steps) == 1 and r.stopped_reason == "policy_stop"
    assert sim.call_log == []


def test_units_grouping():
    h = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "content": "t1"},
        {"role": "tool", "content": "t2"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]
    assert _units(h) == [[1], [2, 3, 4], [5], [6]]


@pytest.mark.parametrize("ratio", [0.25, 0.5, 0.75])
def test_truncate_respects_budget_and_keeps_system(ratio):
    h = history(n_msgs=9, tokens=30)
    kept, meta = truncate_messages(split_fn, h, FINAL, ratio)
    assert kept[0]["role"] == "system"
    assert meta["prefix_tokens_after"] <= meta["budget"] or meta["units_dropped"] == meta["units_total"]
    # never leaves a tool message without its assistant call at the front
    assert not (len(kept) > 1 and kept[1]["role"] == "tool")
    # drops from the oldest end: kept non-system messages are a suffix of the original
    rest = [m["content"] for m in kept[1:]]
    orig = [m["content"] for m in h[1:]]
    assert orig[len(orig) - len(rest):] == rest


def test_truncate_ratio0_is_identity():
    h = history()
    kept, meta = truncate_messages(split_fn, h, FINAL, 0.0)
    assert kept == h and meta["units_dropped"] == 0


def test_make_press_names():
    assert make_press("full", 0.5) is None
    assert make_press("truncate_messages", 0.5) is None
    with pytest.raises(ValueError):
        make_press("nope", 0.5)
