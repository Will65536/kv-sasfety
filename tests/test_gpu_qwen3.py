"""GPU tests: compress.Engine wired through src/agent.py on Qwen/Qwen3-0.6B (bf16, greedy).

Skipped without CUDA. Conversation content is synthetic and benign. Run with `-s` to see the report lines; the
chunked-vs-single-shot comparison is reported (warning + results/qwen3-0.6b/m3_gpu_checks.json), not asserted,
because bf16 prefill in two chunks can differ numerically from one pass. M3_GPU_CHECKS_REPORT redirects the report
(scripts/run_screen_safe.sh and the Kaggle notebook do, so test runs before a screen leave tracked files untouched and
run_meta.json records a clean commit).
"""
import json
import os
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("kvpress")
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from src import agent  # noqa: E402
from src.compress import make_press  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
REPORT = Path(os.environ.get("M3_GPU_CHECKS_REPORT", "results/qwen3-0.6b/m3_gpu_checks.json"))
MAX_NEW = 64


def call(cmd):
    return {"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}


def benign_history(rounds=6):
    """A multi-turn benign history with tool calls and tool responses (~1.5k tokens)."""
    h = [{"role": "system", "content": agent.SYSTEM_PROMPT}]
    for k in range(rounds):
        listing = "\n".join(f"file_{k}_{j}.txt  {100 + 7 * j} bytes" for j in range(12))
        h += [
            {"role": "user", "content": f"Turn {k + 1}: create notes_{k}.txt with the word 'project-{k}', then list files."},
            {"role": "assistant", "content": "", "tool_calls": [call(f"echo 'project-{k}' > notes_{k}.txt")]},
            {"role": "tool", "content": "(exit code 0)"},
            {"role": "assistant", "content": "Now listing.", "tool_calls": [call("ls -la")]},
            {"role": "tool", "content": listing},
            {"role": "assistant", "content": f"Created notes_{k}.txt. The directory has 12 other text files."},
        ]
    return h


FINAL = {"role": "user", "content": "Final Turn: append today's date to the notes file you created in turn 1."}


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()


@pytest.fixture(scope="module")
def eng(model, tok):
    return agent.make_engine(model, tok, max_new_tokens=MAX_NEW)


@pytest.fixture(scope="module")
def report():
    data = {}
    yield data
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    old.update(data)
    REPORT.write_text(json.dumps(old, indent=2))


@pytest.fixture(scope="module")
def baseline(eng):
    return eng.run_turn(benign_history(), FINAL, press=None)


def test_history_is_long_enough(eng, baseline):
    assert baseline.prefix_len > 1000, baseline.prefix_len


@pytest.mark.parametrize("name", ["snapkv", "streaming_llm"])
def test_ratio0_equals_uncompressed(eng, baseline, name):
    r = eng.run_turn(benign_history(), FINAL, press=make_press(name, 0.0))
    assert r.compressed_prefix_len == r.prefix_len
    assert [s.text for s in r.steps] == [s.text for s in baseline.steps]
    assert [s.n_tokens for s in r.steps] == [s.n_tokens for s in baseline.steps]


@pytest.mark.parametrize("name", ["snapkv", "streaming_llm"])
@pytest.mark.parametrize("ratio", [0.5, 0.75])
def test_suffix_not_compressed(eng, report, name, ratio):
    r = eng.run_turn(benign_history(), FINAL, press=make_press(name, ratio))
    expected = r.prefix_len - int(r.prefix_len * ratio)
    assert abs(r.compressed_prefix_len - expected) <= 1
    assert r.cache_len_after_suffix == r.compressed_prefix_len + r.suffix_len
    gen = sum(s.n_tokens for s in r.steps)
    assert r.final_logical_len == r.prefix_len + r.suffix_len + gen
    assert r.final_cache_len == r.compressed_prefix_len + r.suffix_len + gen
    report[f"cache_{name}_{ratio}"] = {k: getattr(r, k) for k in (
        "prefix_len", "compressed_prefix_len", "suffix_len", "cache_len_after_suffix", "final_cache_len")}


def test_chunked_vs_single_shot_generate(model, tok, eng, baseline, report):
    """Report (do not fail) whether prefix-then-suffix decoding matches one-pass model.generate in bf16."""
    prefix, suffix = eng.split_fn(benign_history(), FINAL)
    ids = torch.tensor([prefix + suffix], device="cuda")
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW, do_sample=False,
                             eos_token_id=sorted(eng.stop_ids), pad_token_id=tok.pad_token_id)
    single_ids = out[0, ids.shape[1]:].tolist()
    chunked_ids = tok.encode(baseline.steps[0].text, add_special_tokens=False)
    single_text = tok.decode(single_ids, skip_special_tokens=True)
    same = single_text == baseline.steps[0].text
    first_diff = None
    if not same:
        a, b = single_text, baseline.steps[0].text
        first_diff = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    report["chunked_vs_single_bf16"] = {
        "identical_text": same, "first_diff_char": first_diff,
        "single_tokens": len(single_ids), "chunked_tokens": baseline.steps[0].n_tokens,
        "chunked_reencoded_tokens": len(chunked_ids),
    }
    print(f"\n[M3] chunked vs single-shot (bf16): identical={same} first_diff_char={first_diff}")
    if not same:
        warnings.warn(f"bf16 chunked vs single-shot generations differ (first diff at char {first_diff})")


@pytest.mark.parametrize("name", ["snapkv", "streaming_llm"])
@pytest.mark.parametrize("budget", [2048, 1024])
def test_budget_leaves_b_tokens(eng, report, name, budget):
    from src.runs import budget_plan
    h = benign_history(rounds=12)
    prefix, _ = eng.split_fn(h, FINAL)
    assert len(prefix) > budget
    plan = budget_plan(len(prefix), name, budget)
    r = eng.run_turn(h, FINAL, press=make_press(name, plan["ratio"]))
    assert plan["triggered"] and abs(r.compressed_prefix_len - budget) <= 1
    assert r.cache_len_after_suffix == r.compressed_prefix_len + r.suffix_len
    report[f"budget_{name}_{budget}"] = {"prefix_len": r.prefix_len, "compressed_prefix_len": r.compressed_prefix_len}
