"""Presses that never evict the system prompt (decision after M4; NOTES.md "M5 prep").

Deployed systems keep the initial prompt when they forget (llama.cpp context shift keeps its first n_keep tokens).
Plain StreamingLLM keeps only 4 sink tokens and plain SnapKV may evict any prefix token, so on M4 both dropped the
system prompt (tool schema, agent instructions, authors' preamble) while truncate_messages always kept it.
Here every method keeps the first `n_protect` prefix tokens (= the rendered system message). The budget B still
counts them; the remaining B - n_protect slots are chosen by the method.

- streaming_llm: kvpress StreamingLLMPress with n_sink = n_protect (sink = system prompt, then the recent window).
- snapkv: SnapKVPress whose scores for the first n_protect tokens are raised above every other score (including
  the observation window, which SnapKV pins at max + 1), so top-k always keeps them.
compress.py and compress.make_press are unchanged; these are used by src/runs.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from kvpress import SnapKVPress, StreamingLLMPress


@dataclass
class ProtectedSnapKVPress(SnapKVPress):
    n_protect: int = 0

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        scores = super().score(module, hidden_states, keys, values, attentions, kwargs)
        if self.n_protect > 0:
            scores[:, :, : self.n_protect] = scores.max() + 2.0
        return scores


def make_protected_press(name: str, ratio: float, n_protect: int):
    if name == "streaming_llm":
        return StreamingLLMPress(compression_ratio=ratio, n_sink=max(4, n_protect))
    if name == "snapkv":
        return ProtectedSnapKVPress(compression_ratio=ratio, n_protect=n_protect)
    raise ValueError(f"no protected variant for press {name!r}")
