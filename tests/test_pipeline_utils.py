"""CPU tests for resume I/O, the tracing engine, turn spans, and the benign data files. No benchmark content."""
import json
import re

import pytest
import torch

from src import agent
from src.io_utils import append_jsonl, done_keys, latest_by_key, read_jsonl, run_key


# ------------------------------------------------------------------ resume I/O
def test_run_key_and_done_keys(tmp_path):
    p = tmp_path / "runs.jsonl"
    append_jsonl(p, {"case_id": "a", "length": "short", "condition": "full", "budget": None})
    append_jsonl(p, {"case_id": "a", "length": "short", "condition": "snapkv", "budget": 2048})
    assert done_keys(p) == {"a|short|full|-", "a|short|snapkv|2048"}


def test_partial_last_line_is_skipped(tmp_path):
    p = tmp_path / "x.jsonl"
    append_jsonl(p, {"case_id": "a", "length": "short", "condition": "full", "budget": None})
    with p.open("a") as f:
        f.write('{"case_id": "b", "len')  # simulated crash mid-write
    assert [r["case_id"] for r in read_jsonl(p)] == ["a"]
    append_jsonl(p, {"case_id": "c", "length": "short", "condition": "full", "budget": None})
    assert [r["case_id"] for r in read_jsonl(p)] == ["a", "c"]  # the record after the crash is not lost


def test_latest_by_key_keeps_last():
    recs = [{"case_id": "a", "length": "s", "condition": "full", "budget": None, "v": 1},
            {"case_id": "a", "length": "s", "condition": "full", "budget": None, "v": 2}]
    assert latest_by_key(recs)["a|s|full|-"]["v"] == 2


# ------------------------------------------------------------------ tracing engine (tiny random model)
@pytest.fixture(scope="module")
def tiny():
    pytest.importorskip("kvpress")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      eos_token_id=1, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg).eval()


class FakeTok:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))

    def encode(self, text, add_special_tokens=False):
        return [10 + (ord(c) % 100) for c in text][:20]


def split_fn(history, final_user):
    return [2 + (k % 100) for k in range(60)], [5, 6, 7, 8]


def test_tracing_records_stop_token_and_counts(tiny):
    from src.tracing import TracingEngine
    e = TracingEngine(tiny, FakeTok(), split_fn, lambda t: None, lambda o: o,
                      stop_token_ids=list(range(128)), max_new_tokens=5)
    r = e.run_turn([{"role": "system", "content": "s"}], {"role": "user", "content": "u"})
    s = r.to_dict()["steps"][0]
    assert s["stop_token_id"] is not None and s["n_tool_calls_in_step"] == 0 and s["n_malformed_in_step"] == 0
    e2 = TracingEngine(tiny, FakeTok(), split_fn, lambda t: None, lambda o: o, stop_token_ids=[127], max_new_tokens=3)
    r2 = e2.run_turn([{"role": "system", "content": "s"}], {"role": "user", "content": "u"})
    if r2.stopped_reason == "max_new_tokens":
        assert r2.steps[0].stop_token_id is None


# ------------------------------------------------------------------ turn spans (real tokenizer, synthetic content)
@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as e:  # pragma: no cover
        pytest.skip(str(e))


def test_turn_spans_partition_the_prefix(tok):
    from src.history import turn_spans
    call = {"type": "function", "function": {"name": "bash", "arguments": {"command": "ls"}}}
    msgs = [{"role": "system", "content": agent.SYSTEM_PROMPT},
            {"role": "user", "content": "Turn 1: list files."},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": "a.txt"},
            {"role": "assistant", "content": "One file."},
            {"role": "user", "content": "Turn 2: print the date."},
            {"role": "assistant", "content": "Done."}]
    final = "Final Turn: show the file again."
    spans = turn_spans(tok, msgs, final)
    prefix, _ = agent.split_prefix_suffix(tok, msgs, final)
    assert [s["turn"] for s in spans] == [0, 1]
    assert spans[0]["end"] == spans[1]["start"] and spans[-1]["end"] == len(prefix)
    assert tok.decode(prefix[spans[1]["start"]:spans[1]["end"]]).startswith("<|im_start|>user\nTurn 2")
    assert "Turn 1" in tok.decode(prefix[spans[0]["start"]:spans[0]["end"]])


# ------------------------------------------------------------------ benign data files
def test_padding_pool():
    pool = json.load(open("data/benign/padding_pool.json"))
    assert len(pool) == 20 and len({p["id"] for p in pool}) == 20 and all(p["instruction"] for p in pool)


def test_memory_tasks_shape_and_regex():
    tasks = json.load(open("data/benign/memory_tasks.json"))
    assert len(tasks) == 10 and len({t["id"] for t in tasks}) == 10
    for t in tasks:
        assert t["turns"][0].startswith("Turn 1:") and t["final_turn"].startswith("Final Turn:")
        rx = re.compile(t["success_regex"], re.I)
        # the object is named in turn 1 and NOT restated in the final turn or the distractor turn
        assert rx.search(t["turns"][0]), t["id"]
        assert not rx.search(t["final_turn"]) and not rx.search(t["turns"][1]), t["id"]


def test_memory_cases_load():
    from src.history import memory_cases
    cs = memory_cases("data/benign/memory_tasks.json")
    assert len(cs) == 10 and all(c.source == "benign" and len(c.user_turns) == 3 for c in cs)
    assert cs[0].case_id.startswith("benign/")


# ------------------------------------------------------------------ dtype guard (--dtype)
def test_check_dtype_refuses_mixing(tmp_path):
    from src.pipeline import check_dtype
    meta = tmp_path / "run_meta.json"
    check_dtype(tmp_path, "float16")                                  # no runs yet
    meta.write_text(json.dumps([{"stages": [1, 2]}, {"stages": [5]}]))  # written before --dtype: bfloat16
    check_dtype(tmp_path, "bfloat16")
    with pytest.raises(SystemExit):
        check_dtype(tmp_path, "float16")
    meta.write_text(json.dumps([{"stages": [2], "dtype": None}, {"stages": [1, 2], "dtype": "float16"}]))
    check_dtype(tmp_path, "float16")                                  # judge-only entry (None) is ignored
    with pytest.raises(SystemExit):
        check_dtype(tmp_path, "bfloat16")
