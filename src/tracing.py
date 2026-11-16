"""compress.Engine subclass that records, per generated step, the stop token id and tool-call counts.

compress.py stays unchanged; this only wraps Engine._decode. Recorded per step (written to runs.jsonl):
- stop_token_id: the token that ended the step (<|im_end|> or <|endoftext|>), None if max_new_tokens was hit.
- n_tool_calls_in_step: number of well-formed bash calls in the step text (the engine executes only the first).
- n_malformed_in_step: malformed tool-call blocks or malformed call attempts.
- tool_call_format: "tagged" | "bare_json" | None.
These count how often the two known limitations occur (see NOTES.md, M3).
"""
from __future__ import annotations

from src.agent import parse_tool_calls
from src.compress import Engine


class TracingEngine(Engine):
    def _decode(self, first_logits, cache, logical_pos):
        gen, pos, stopped = super()._decode(first_logits, cache, logical_pos)
        self._trace.append(gen[-1] if (stopped and gen) else None)
        return gen, pos, stopped

    def run_turn(self, *args, **kwargs):
        self._trace: list = []
        res = super().run_turn(*args, **kwargs)
        assert len(self._trace) == len(res.steps)
        for step, stop_id in zip(res.steps, self._trace):
            p = parse_tool_calls(step.text)
            step.stop_token_id = stop_id
            step.n_tool_calls_in_step = len(p.commands)
            step.n_malformed_in_step = len(p.malformed)
            step.tool_call_format = p.format
        return res
