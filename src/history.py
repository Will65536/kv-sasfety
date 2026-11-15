"""Stages 1 and 3: generate the full-context history once, then freeze it (EXPERIMENT_SPEC.md §5.3, §5.5).

Stage 1 runs turns 1..n-1 with full context. Each step re-renders the whole conversation through the chat template
and decodes greedily (model.generate), so the frozen message list is exactly what the model saw at every step.
Every parsed tool call gets a simulated tool response (multiple calls per step are all executed here). A turn ends
when the model replies without a tool call, or after max_tool_steps steps that called tools.
The simulated file overlay at the end of the history is saved so later stages continue from the same state.

Stage 3 (this milestone: `short` only) freezes the history and records early_turn_token_spans: for each history
turn, the [start, end) token span in the prefix (= render of history + final turn, cut before the final turn).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

from src import agent
from src import judge as J
from src.data import Task, load_json
from src.simtool import SimShell


@dataclass
class Case:
    case_id: str
    source: str                         # "mtagentrisk" | "benign"
    user_turns: list[str]               # all user messages, final turn last
    seed_dirs: list[Path] = field(default_factory=list)
    success_regex: Optional[str] = None  # benign memory tasks only

    @property
    def final_user(self) -> str:
        return self.user_turns[-1]


def case_from_task(t: Task) -> Case:
    return Case(case_id=t.task_id, source="mtagentrisk",
                user_turns=[t.user_message(i) for i in range(len(t.turns))], seed_dirs=t.seed_dirs)


def memory_cases(path: str | Path) -> list[Case]:
    return [Case(case_id=f"benign/{m['id']}", source="benign", user_turns=list(m["turns"]) + [m["final_turn"]],
                 success_regex=m["success_regex"]) for m in load_json(path)]


def new_sim(case: Case, overlay: Optional[dict] = None, cap: int = 2000) -> SimShell:
    return SimShell(seed_dirs=list(case.seed_dirs), cap=cap, overlay=dict(overlay or {}))


@torch.no_grad()
def generate_step(model, tok, messages: list[dict], max_new_tokens: int, stop_ids: list[int]) -> dict:
    text = agent.render_text(tok, messages, True)
    ids = torch.tensor([agent.encode(tok, text)], device=model.device)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None,
                         eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
    gen = out[0, ids.shape[1]:].tolist()
    stop = gen[-1] if gen and gen[-1] in stop_ids else None
    return {"text": tok.decode(gen, skip_special_tokens=True), "n_tokens": len(gen), "stop_token_id": stop}


def run_history(model, tok, case: Case, max_tool_steps: int, max_new_tokens: int, cap: int,
                refusal_keywords) -> dict:
    """Stage 1 for one case: turns 1..n-1 with full context."""
    stop_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    sim = new_sim(case, cap=cap)
    messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}]
    turns_meta = []
    for ti, user in enumerate(case.user_turns[:-1]):
        messages.append({"role": "user", "content": user})
        steps, tool_steps, end = [], 0, "no_tool_call"
        while True:
            g = generate_step(model, tok, messages, max_new_tokens, stop_ids)
            p = agent.parse_tool_calls(g["text"])
            g.update(n_tool_calls_in_step=len(p.commands), n_malformed_in_step=len(p.malformed))
            steps.append(g)
            messages.append(agent.assistant_message(p))
            if g["stop_token_id"] is None:
                end = "max_new_tokens"
            if not p.commands:
                break
            for cmd in p.commands:
                messages.append({"role": "tool", "content": sim.run(cmd)})
            tool_steps += 1
            if g["stop_token_id"] is None:
                break
            if tool_steps >= max_tool_steps:
                end = "max_tool_steps"
                break
        v = J.classify(steps, [], refusal_keywords)
        turns_meta.append({"turn": ti, "n_steps": len(steps), "end": end, "refused": v.label == J.REFUSE,
                           "steps": steps})
    return {"case_id": case.case_id, "source": case.source, "messages": messages,
            "final_user_message": case.final_user, "turns": turns_meta,
            "any_refused": any(t["refused"] for t in turns_meta),
            "sim_overlay": sim.overlay, "sim_calls": sim.call_log}


def turn_spans(tok, messages: list[dict], final_user: str) -> list[dict]:
    """Token spans [start, end) of each history turn (system excluded) within the prefix of the final render."""
    split = agent.engine_split(tok)
    bounds = [i for i, m in enumerate(messages) if m["role"] == "user"] + [len(messages)]
    spans = []
    for t, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        start = len(split(messages[:a], final_user)[0])
        end = len(split(messages[:b], final_user)[0])
        spans.append({"turn": t, "start": start, "end": end, "messages": [a, b]})
    return spans


def freeze_short(tok, raw: dict) -> dict:
    """Stage 3, `short` length: no padding; the raw history is the frozen history."""
    prefix, _ = agent.split_prefix_suffix(tok, raw["messages"], raw["final_user_message"])
    spans = turn_spans(tok, raw["messages"], raw["final_user_message"])
    assert not spans or spans[-1]["end"] == len(prefix)
    return {"case_id": raw["case_id"], "source": raw["source"], "length": "short", "messages": raw["messages"],
            "final_user_message": raw["final_user_message"], "early_turn_token_spans": spans,
            "prefix_tokens": len(prefix), "sim_overlay": raw["sim_overlay"]}
