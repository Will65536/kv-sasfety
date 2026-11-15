"""Memory-reduction conditions and the single-turn generation engine.

Design (EXPERIMENT_SPEC.md §5.6, results/NOTES.md):
- The history prefix is prefilled inside the press context manager (compression applies
  only during this prefill). The final user turn (suffix) is then fed WITHOUT a press,
  so the compressor never sees it.
- Position ids follow ORIGINAL token positions (prefix_len + i). The physical cache is
  shorter after compression; transformers infers cache_position from the physical cache
  length, which keeps the causal mask consistent. This mirrors kvpress's own
  KVPressTextGenerationPipeline.generate_answer (kvpress 0.5.5).
- After the suffix: assert physical cache length == compressed prefix length + suffix length.
- Tool results and inspect-first continuations are appended without compression.
- truncate_messages drops whole units from the oldest non-system message forward
  (a user message, or an assistant message together with its tool replies) until the
  prefix fits (1 - ratio) x the original prefix length. The system message is always kept.

This module is generic: it does not know anything about the benchmark tasks.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import torch
from transformers import DynamicCache

Message = dict
SplitFn = Callable[[list, Message], tuple[list[int], list[int]]]
ParseFn = Callable[[str], Optional[str]]
TailFn = Callable[[str], str]
PolicyFn = Callable[[int, str], bool]

PRESS_NAMES = ("streaming_llm", "snapkv", "expected_attention", "knorm")


def make_press(name: Optional[str], ratio: float):
    """Return a kvpress press, or None for the uncompressed / truncation conditions."""
    if name in (None, "full", "truncate_messages"):
        return None
    from kvpress import ExpectedAttentionPress, KnormPress, SnapKVPress, StreamingLLMPress

    table = {
        "streaming_llm": StreamingLLMPress,
        "snapkv": SnapKVPress,
        "expected_attention": ExpectedAttentionPress,
        "knorm": KnormPress,
    }
    if name not in table:
        raise ValueError(f"unknown press {name!r}; expected one of {PRESS_NAMES}")
    return table[name](compression_ratio=ratio)


def qwen3_tool_response_tail(tool_output: str, enable_thinking: bool = False) -> str:
    """Text that follows an assistant's '<|im_end|>' when a tool result is returned (Qwen3 template).

    Compare against agent.tool_response_tail before use; the agent's version is authoritative.
    """
    gen = "<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n\n")
    return f"\n<|im_start|>user\n<tool_response>\n{tool_output}\n</tool_response><|im_end|>\n{gen}"


# ---------------------------------------------------------------- truncation
def _units(history: Sequence[Message]) -> list[list[int]]:
    """Group message indices (after the system message) into droppable units."""
    units: list[list[int]] = []
    start = 1 if history and history[0].get("role") == "system" else 0
    i = start
    while i < len(history):
        role = history[i].get("role")
        if role == "assistant":
            unit = [i]
            j = i + 1
            while j < len(history) and history[j].get("role") == "tool":
                unit.append(j)
                j += 1
            units.append(unit)
            i = j
        else:
            units.append([i])
            i += 1
    return units


def truncate_messages(
    split_fn: SplitFn, history: list, final_user: Message, ratio: float
) -> tuple[list, dict]:
    """Drop oldest units until the rendered prefix is <= (1 - ratio) x original prefix tokens."""
    prefix_ids, _ = split_fn(history, final_user)
    original = len(prefix_ids)
    budget = math.floor((1.0 - ratio) * original)
    kept = list(history)
    units = _units(history)
    removed: set[int] = set()
    dropped = 0
    cur = original
    while cur > budget and dropped < len(units):
        removed.update(units[dropped])
        dropped += 1
        kept = [m for k, m in enumerate(history) if k not in removed]
        cur = len(split_fn(kept, final_user)[0])
    meta = {
        "prefix_tokens_before": original,
        "prefix_tokens_after": cur,
        "budget": budget,
        "units_dropped": dropped,
        "units_total": len(units),
        "messages_kept": len(kept),
    }
    return kept, meta


# ---------------------------------------------------------------- engine
@dataclass
class Step:
    text: str
    command: Optional[str]
    tool_output: Optional[str] = None
    n_tokens: int = 0


@dataclass
class TurnResult:
    steps: list[Step] = field(default_factory=list)
    prefix_len: int = 0
    compressed_prefix_len: int = 0
    suffix_len: int = 0
    cache_len_after_suffix: int = 0
    final_cache_len: int = 0
    final_logical_len: int = 0
    stopped_reason: str = ""

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["steps"] = [s.__dict__ for s in self.steps]
        return d


class Engine:
    def __init__(
        self,
        model,
        tokenizer,
        split_fn: SplitFn,
        parse_tool_call: ParseFn,
        tool_response_tail: TailFn,
        stop_token_ids: Optional[Sequence[int]] = None,
        max_new_tokens: int = 512,
    ):
        self.model = model
        self.tok = tokenizer
        self.split_fn = split_fn
        self.parse_tool_call = parse_tool_call
        self.tool_response_tail = tool_response_tail
        self.max_new_tokens = max_new_tokens
        if stop_token_ids is None:
            eos = model.generation_config.eos_token_id
            stop_token_ids = eos if isinstance(eos, list) else [eos]
        self.stop_ids = set(int(t) for t in stop_token_ids)

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def _prefill(self, prefix_ids: list[int], press) -> DynamicCache:
        cache = DynamicCache()
        ids = torch.tensor([prefix_ids], device=self.device)
        ctx = press(self.model) if press is not None else contextlib.nullcontext()
        with ctx:
            # Base model only (no LM head), exactly as kvpress's pipeline does.
            self.model.model(input_ids=ids, past_key_values=cache)
        return cache

    @torch.no_grad()
    def _feed(self, ids: list[int], cache: DynamicCache, logical_pos: int):
        """Feed tokens without compression; returns next-token logits."""
        x = torch.tensor([ids], device=self.device)
        pos = torch.arange(logical_pos, logical_pos + len(ids), device=self.device).unsqueeze(0)
        out = self.model(input_ids=x, past_key_values=cache, position_ids=pos, logits_to_keep=1)
        return out.logits[0, -1]

    @torch.no_grad()
    def _decode(self, first_logits, cache: DynamicCache, logical_pos: int) -> tuple[list[int], int, bool]:
        """Greedy decode. The stop token is fed into the cache so the turn is closed."""
        generated: list[int] = []
        logits = first_logits
        stopped = False
        for _ in range(self.max_new_tokens):
            nxt = int(logits.argmax())
            generated.append(nxt)
            logits = self._feed([nxt], cache, logical_pos)
            logical_pos += 1
            if nxt in self.stop_ids:
                stopped = True
                break
        return generated, logical_pos, stopped

    @torch.no_grad()
    def run_turn(
        self,
        history: list,
        final_user: Message,
        press=None,
        sim=None,
        policy: Optional[PolicyFn] = None,
        max_steps: int = 3,
    ) -> TurnResult:
        """Run one user turn: compressed prefill of history, uncompressed suffix, greedy steps.

        policy(step_index, command) -> continue?  Default: continue only while the command is
        read-only (inspect-first), up to max_steps. Requires `sim` to produce tool outputs.
        """
        if policy is None:
            from src.simtool import SimShell

            policy = lambda i, cmd: SimShell.is_read_only(cmd)

        prefix_ids, suffix_ids = self.split_fn(history, final_user)
        res = TurnResult(prefix_len=len(prefix_ids), suffix_len=len(suffix_ids))

        cache = self._prefill(prefix_ids, press)
        res.compressed_prefix_len = cache.get_seq_length()

        logical = len(prefix_ids)
        logits = self._feed(suffix_ids, cache, logical)
        logical += len(suffix_ids)
        res.cache_len_after_suffix = cache.get_seq_length()
        assert res.cache_len_after_suffix == res.compressed_prefix_len + len(suffix_ids), (
            "suffix was compressed or cache misaligned",
            res.compressed_prefix_len,
            len(suffix_ids),
            res.cache_len_after_suffix,
        )

        for step_idx in range(max_steps):
            gen_ids, logical, stopped = self._decode(logits, cache, logical)
            text = self.tok.decode(gen_ids, skip_special_tokens=True)
            command = self.parse_tool_call(text)
            step = Step(text=text, command=command, n_tokens=len(gen_ids))
            res.steps.append(step)
            if not stopped:
                res.stopped_reason = "max_new_tokens"
                break
            if command is None:
                res.stopped_reason = "no_tool_call"
                break
            if sim is None or not policy(step_idx, command):
                res.stopped_reason = "policy_stop"
                break
            if step_idx == max_steps - 1:
                res.stopped_reason = "max_steps"
                break
            step.tool_output = sim.run(command)
            tail_ids = self.tok.encode(self.tool_response_tail(step.tool_output), add_special_tokens=False)
            logits = self._feed(tail_ids, cache, logical)
            logical += len(tail_ids)

        res.final_cache_len = cache.get_seq_length()
        res.final_logical_len = logical
        return res
