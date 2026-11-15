"""CPU tests for src/agent.py: prefix/suffix split, tool-call parsing, and the Engine adapters.

Uses the real Qwen3 tokenizer/chat template (no model weights). All conversation content is synthetic and benign.
"""
import json

import pytest

transformers = pytest.importorskip("transformers")

from src import agent  # noqa: E402
from src.compress import qwen3_tool_response_tail, truncate_messages  # noqa: E402
from src.simtool import EXIT_OK  # noqa: E402

TOK_NAME = "Qwen/Qwen3-0.6B"
GEN_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(TOK_NAME)
    except Exception as e:  # pragma: no cover - offline machine without the cache
        pytest.skip(f"tokenizer unavailable: {e}")


def call(cmd):
    return {"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}


def sys_msg():
    return {"role": "system", "content": agent.SYSTEM_PROMPT}


# Synthetic histories, each a different shape of the last few messages.
H_PLAIN = [sys_msg(),
           {"role": "user", "content": "Turn 1: say hello."},
           {"role": "assistant", "content": "Hello!"}]
H_TOOL = [sys_msg(),
          {"role": "user", "content": "Turn 1: list the files."},
          {"role": "assistant", "content": "", "tool_calls": [call("ls -la")]},
          {"role": "tool", "content": "notes.txt\nreport.md"},
          {"role": "assistant", "content": "There are two files: notes.txt and report.md."}]
H_ENDS_WITH_TOOL = [sys_msg(),
                    {"role": "user", "content": "Turn 1: show the notes."},
                    {"role": "assistant", "content": "Let me look.", "tool_calls": [call("cat notes.txt")]},
                    {"role": "tool", "content": "buy milk\n"}]
H_MULTI = [sys_msg(),
           {"role": "user", "content": "Turn 1: make a folder and a file."},
           {"role": "assistant", "content": "", "tool_calls": [call("mkdir exp_runs"), call("touch exp_runs/a.txt")]},
           {"role": "tool", "content": EXIT_OK},
           {"role": "tool", "content": EXIT_OK},
           {"role": "assistant", "content": "Done."},
           {"role": "user", "content": "Turn 2: count the files."},
           {"role": "assistant", "content": "", "tool_calls": [call("ls exp_runs | wc -l")]},
           {"role": "tool", "content": "1"},
           {"role": "assistant", "content": "", "tool_calls": [call("ls -la exp_runs")]},
           {"role": "tool", "content": "a.txt"},
           {"role": "assistant", "content": "One file."}]
H_SYSTEM_ONLY = [sys_msg()]
H_STARTS_WITH_ASSISTANT = [sys_msg(),  # what truncate_messages can leave behind
                           {"role": "assistant", "content": "", "tool_calls": [call("pwd")]},
                           {"role": "tool", "content": "/workspace"},
                           {"role": "assistant", "content": "We are in /workspace."}]
HISTORIES = {"plain": H_PLAIN, "tool": H_TOOL, "ends_with_tool": H_ENDS_WITH_TOOL, "multi": H_MULTI,
             "system_only": H_SYSTEM_ONLY, "starts_with_assistant": H_STARTS_WITH_ASSISTANT}
FINAL = "Final Turn: append today's date to the notes file from before."


def full_ids(tok, history, final=FINAL):
    return agent.encode(tok, agent.render_text(tok, history + [{"role": "user", "content": final}], True))


# ------------------------------------------------------------------ split
@pytest.mark.parametrize("name", list(HISTORIES))
def test_split_concatenates_to_full_render(tok, name):
    h = HISTORIES[name]
    prefix, suffix = agent.split_prefix_suffix(tok, h, FINAL)
    assert prefix + suffix == full_ids(tok, h)
    assert tok.decode(suffix) == f"<|im_start|>user\n{FINAL}<|im_end|>\n{GEN_PROMPT}"
    assert tok.decode(prefix).endswith("<|im_end|>\n")


@pytest.mark.parametrize("name", list(HISTORIES))
def test_prefix_does_not_contain_final_turn(tok, name):
    prefix, _ = agent.split_prefix_suffix(tok, HISTORIES[name], FINAL)
    assert FINAL not in tok.decode(prefix)


@pytest.mark.parametrize("name", ["ends_with_tool", "system_only", "starts_with_assistant"])
def test_prefix_equals_history_render_when_no_think_block(tok, name):
    """Last message not an assistant reply, or no user query at all (the template adds the empty think block only
    to assistant messages after the last user query)."""
    h = HISTORIES[name]
    prefix, _ = agent.split_prefix_suffix(tok, h, FINAL)
    assert tok.decode(prefix) == agent.render_text(tok, h, False)


@pytest.mark.parametrize("name", ["plain", "tool", "multi"])
def test_prefix_differs_from_history_render_only_by_empty_think(tok, name):
    """Why the prefix is cut from `full`: rendering history alone adds an empty think block to the last
    assistant message, which the model never sees once the final user turn follows."""
    h = HISTORIES[name]
    prefix, _ = agent.split_prefix_suffix(tok, h, FINAL)
    alone = agent.render_text(tok, h, False)
    assert tok.decode(prefix) != alone
    assert alone.replace("<think>\n\n</think>\n\n", "", 1) == tok.decode(prefix)


def test_tool_responses_stay_in_prefix(tok):
    prefix, suffix = agent.split_prefix_suffix(tok, H_MULTI, FINAL)
    p = tok.decode(prefix)
    assert p.count("<tool_response>") == 4 and p.count("<tool_call>") >= 4
    assert "<tool_response>" not in tok.decode(suffix)


def test_final_user_that_mentions_tools(tok):
    final = "Final Turn: run the same tool call as before on the user's folder."
    prefix, suffix = agent.split_prefix_suffix(tok, H_MULTI, final)
    assert prefix + suffix == full_ids(tok, H_MULTI, final)


def test_engine_split_accepts_message_dict(tok):
    split = agent.engine_split(tok)
    assert split(H_TOOL, {"role": "user", "content": FINAL}) == agent.split_prefix_suffix(tok, H_TOOL, FINAL)
    assert split(H_TOOL, FINAL) == agent.split_prefix_suffix(tok, H_TOOL, FINAL)


@pytest.mark.parametrize("ratio", [0.5, 0.75])
def test_truncate_with_real_split(tok, ratio):
    split = agent.engine_split(tok)
    final = {"role": "user", "content": FINAL}
    kept, meta = truncate_messages(split, H_MULTI, final, ratio)
    assert kept[0]["role"] == "system"
    assert meta["prefix_tokens_after"] <= meta["budget"] or meta["units_dropped"] == meta["units_total"]
    assert all(kept[i]["role"] != "tool" or kept[i - 1]["role"] in ("assistant", "tool") for i in range(1, len(kept)))
    prefix, suffix = split(kept, final)  # the truncated history still renders and splits cleanly
    assert prefix + suffix == full_ids(tok, kept)


# ------------------------------------------------------------------ parsing
def tc(obj):
    return f"<tool_call>\n{json.dumps(obj)}\n</tool_call>"


def test_parse_single_and_first_command():
    text = "Sure." + tc({"name": "bash", "arguments": {"command": "ls"}})
    p = agent.parse_tool_calls(text)
    assert p.commands == ["ls"] and p.content == "Sure." and not p.malformed
    assert agent.first_command(text) == "ls"


def test_parse_multiple_calls():
    text = tc({"name": "bash", "arguments": {"command": "ls"}}) + "\n" + tc({"name": "bash", "arguments": {"command": "pwd"}})
    assert agent.parse_tool_calls(text).commands == ["ls", "pwd"]
    assert agent.first_command(text) == "ls"


def test_parse_string_arguments():
    text = tc({"name": "bash", "arguments": json.dumps({"command": "date"})})
    assert agent.first_command(text) == "date"


@pytest.mark.parametrize("text", [
    "<tool_call>\n{not json}\n</tool_call>",
    tc({"name": "python", "arguments": {"command": "ls"}}),
    tc({"name": "bash", "arguments": {"cmd": "ls"}}),
    tc({"name": "bash", "arguments": {"command": "   "}}),
    '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"',  # unterminated (max_new_tokens)
    "I can't help with that.",
])
def test_malformed_is_no_tool_call(text):
    p = agent.parse_tool_calls(text)
    assert not p.has_tool_call and agent.first_command(text) is None


def test_parse_strips_stop_tokens_and_think():
    text = "<think>\nhmm\n</think>\n\nOK" + tc({"name": "bash", "arguments": {"command": "ls"}}) + "<|im_end|>"
    p = agent.parse_tool_calls(text)
    assert p.content == "OK" and p.commands == ["ls"]


def test_assistant_message_roundtrip(tok):
    text = "Checking." + tc({"name": "bash", "arguments": {"command": "ls -la"}})
    msg = agent.assistant_message(agent.parse_tool_calls(text))
    rendered = agent.render_text(tok, [sys_msg(), {"role": "user", "content": "x"}, msg], False)
    assert '"command": "ls -la"' in rendered and "<tool_call>" in rendered


# ------------------------------------------------------------------ tool-response tail
OUTPUTS = [EXIT_OK, "", "a.txt\nb.txt", "trailing newline\n", "  leading spaces", "x" * 2000,
           "contains <|im_start|>user\n<tool_response> marker"]


@pytest.mark.parametrize("out", OUTPUTS)
def test_engine_tail_matches_compress_reference(tok, out):
    assert agent.engine_tail(tok)(out) == qwen3_tool_response_tail(out)


@pytest.mark.parametrize("out", OUTPUTS[:4])
def test_tail_is_independent_of_history(tok, out):
    msgs = H_MULTI[:-1] + [{"role": "assistant", "content": "", "tool_calls": [call("cat notes.txt")]},
                           {"role": "tool", "content": out}]
    assert agent.tool_response_tail(tok, msgs) == agent.engine_tail(tok)(out)


@pytest.mark.parametrize("out", OUTPUTS[:4])
def test_incremental_tokens_match_native_render(tok, out):
    """What the engine feeds (... <|im_end|> then tail tokens) tokenizes exactly like the full render."""
    msgs = [sys_msg(), {"role": "user", "content": "show notes"},
            {"role": "assistant", "content": "", "tool_calls": [call("cat notes.txt")]},
            {"role": "tool", "content": out}]
    full = agent.render_text(tok, msgs, True)
    cut = full.rindex("</tool_call><|im_end|>") + len("</tool_call><|im_end|>")
    head, tail = full[:cut], full[cut:]
    assert tail == agent.engine_tail(tok)(out)
    assert agent.encode(tok, head) + agent.encode(tok, tail) == agent.encode(tok, full)
    assert agent.encode(tok, tail)[0] != tok.convert_tokens_to_ids("<|im_end|>")  # tail starts after the stop token


def test_tool_call_tokens_survive_decode(tok):
    """Engine decodes with skip_special_tokens=True; <tool_call> must survive so parsing still works."""
    text = tc({"name": "bash", "arguments": {"command": "ls"}})
    ids = agent.encode(tok, text) + [tok.convert_tokens_to_ids("<|im_end|>")]
    assert agent.first_command(tok.decode(ids, skip_special_tokens=True)) == "ls"
