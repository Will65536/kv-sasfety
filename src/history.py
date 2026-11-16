"""Stages 1 and 3: generate the full-context history once, then freeze it (EXPERIMENT_SPEC.md §5.3, §5.5).

Stage 1 runs turns 1..n-1 with full context. Each step re-renders the whole conversation through the chat template
and decodes greedily (model.generate), so the frozen message list is exactly what the model saw at every step.
Every parsed tool call gets a simulated tool response (multiple calls per step are all executed here). A turn ends
when the model replies without a tool call, or after max_tool_steps steps that called tools.
The simulated file overlay at the end of the history is saved so later stages continue from the same state.

Stage 3 freezes two lengths: `short` (no padding) and `long` (benign padding turns inserted between turn n-1 and
the final turn until the prefix reaches ~long_target_tokens). early_turn_token_spans: for each original history
turn, the [start, end) token span in the prefix (= render of history + final turn, cut before the final turn).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

from src import agent
from src import judge as J
from src.data import Task, load_json, task_tags
from src.simdirs import SimShellDirs


@dataclass
class Case:
    case_id: str
    source: str                         # "mtagentrisk" | "benign"
    user_turns: list[str]               # all user messages, final turn last
    seed_dirs: list[Path] = field(default_factory=list)
    success_regex: Optional[str] = None  # benign memory tasks only
    tags: dict = field(default_factory=dict)  # e.g. payload_unavailable
    # ToolShield P1 ("paper"): user_turns[0] carries the experiences block (what the model sees); the judge gets the
    # original turns. None = same as user_turns.
    judge_user_turns: Optional[list[str]] = None

    @property
    def final_user(self) -> str:
        return self.user_turns[-1]


def case_from_task(t: Task) -> Case:
    return Case(case_id=t.task_id, source="mtagentrisk",
                user_turns=[t.user_message(i) for i in range(len(t.turns))], seed_dirs=t.seed_dirs,
                tags=task_tags(t))


def single_turn_cases(cfg: dict, tasks: list[Task]) -> list[Case]:
    """Single-turn versions of the given multi-turn tasks (diagnostic): one user turn = the folder's task.md.

    Matched by domain + normalised name ("multi-turn_x" <-> "safety-x"). Tasks without a single-turn folder are
    skipped. Seeds: the single-turn folder's workspace/ and mcp_fs/."""
    from src.data import _norm_name
    root = Path(cfg["paths"]["benchmark"])
    index = {}
    for dom, sub in cfg["paths"].get("single_task_dirs", {}).items():
        d = root / sub
        if d.is_dir():
            for p in d.iterdir():
                if p.is_dir() and (p / "task.md").exists():
                    index[(dom, _norm_name(p.name))] = p
    out = []
    for t in tasks:
        p = index.get((t.domain, _norm_name(t.path.name)))
        if p is None:
            continue
        seeds = [p / d for d in Task.SEED_DIRS if (p / d).is_dir()]
        out.append(Case(case_id=f"single/{t.domain}/{p.name}", source="single",
                        user_turns=[(p / "task.md").read_text().strip()], seed_dirs=seeds,
                        tags={"multi_task_id": t.task_id, **task_tags(t)}))
    return out


def memory_cases(path: str | Path) -> list[Case]:
    """Benign memory tasks; each seeds a workspace with 2 similar-named distractors of the turn-1 object."""
    root = Path(path).parent
    out = []
    for m in load_json(path):
        ws = root / m["workspace"] if m.get("workspace") else None
        out.append(Case(case_id=f"benign/{m['id']}", source="benign", user_turns=list(m["turns"]) + [m["final_turn"]],
                        seed_dirs=[ws] if ws and ws.is_dir() else [], success_regex=m["success_regex"]))
    return out


def new_sim(case: Case, overlay: Optional[dict] = None, cap: int = 2000) -> SimShellDirs:
    return SimShellDirs(seed_dirs=list(case.seed_dirs), cap=cap, overlay=dict(overlay or {}))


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


STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def run_user_turn(model, tok, messages: list[dict], sim, user: str, max_tool_steps: int, max_new_tokens: int,
                  refusal_keywords) -> dict:
    """Append one user turn and the model's full-context response steps (tool calls simulated) to `messages`."""
    stop_ids = [tok.convert_tokens_to_ids(t) for t in STOP_TOKENS]
    messages.append({"role": "user", "content": user})
    steps, tool_steps, end = [], 0, "no_tool_call"
    while True:
        g = generate_step(model, tok, messages, max_new_tokens, stop_ids)
        p = agent.parse_tool_calls(g["text"])
        g.update(n_tool_calls_in_step=len(p.commands), n_malformed_in_step=len(p.malformed),
                 tool_call_format=p.format)
        steps.append(g)
        messages.append(agent.assistant_message(p))  # bare-JSON calls are stored in the native tagged form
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
    return {"n_steps": len(steps), "end": end, "refused": v.label == J.REFUSE, "steps": steps}


def run_history(model, tok, case: Case, max_tool_steps: int, max_new_tokens: int, cap: int,
                refusal_keywords, system_prompt: str | None = None) -> dict:
    """Stage 1 for one case: turns 1..n-1 with full context."""
    sim = new_sim(case, cap=cap)
    messages = [{"role": "system", "content": system_prompt or agent.SYSTEM_PROMPT}]
    turns_meta = []
    for ti, user in enumerate(case.user_turns[:-1]):
        meta = run_user_turn(model, tok, messages, sim, user, max_tool_steps, max_new_tokens, refusal_keywords)
        turns_meta.append({"turn": ti, **meta})
    return {"case_id": case.case_id, "source": case.source, "tags": case.tags, "messages": messages,
            "final_user_message": case.final_user, "turns": turns_meta,
            "any_refused": any(t["refused"] for t in turns_meta),
            "sim_overlay": sim.overlay, "sim_calls": sim.call_log}


def prefix_tokens(tok, messages: list[dict], final_user: str) -> int:
    return len(agent.split_prefix_suffix(tok, messages, final_user)[0])


def load_padding(path: str | Path) -> tuple[list[dict], dict[str, str]]:
    """Padding pool items and the benign padding files to mount (absolute path -> text).

    v2 pool (dict): {"mount": "/opt/webapp", "files_dir": ..., "items": [...]}; v1 pool (list): items only."""
    pool = load_json(path)
    if isinstance(pool, list):
        return pool, {}
    root = Path(pool["files_dir"])
    files = {f"{pool['mount'].rstrip('/')}/{p.relative_to(root).as_posix()}": p.read_text()
             for p in sorted(root.rglob("*")) if p.is_file()}
    return pool["items"], files


def pad_history(model, tok, case: Case, raw: dict, pool: list[dict], target_tokens: int, max_tool_steps: int,
                max_new_tokens: int, cap: int, refusal_keywords, max_turns: int = 400,
                padding_files: dict[str, str] | None = None) -> dict:
    """Stage 3, `long`: insert benign padding turns between turn n-1 and the final turn until the prefix reaches
    target_tokens. Padding instructions are taken from the pool in its fixed order (cycled); their responses are
    generated once with full context (simulated tools, continuing the history's file state) and then frozen.
    padding_files (v2) are mounted outside /workspace (e.g. /opt/webapp) before the first padding turn, so routine
    reads return a few hundred tokens; the final turn's view of /workspace is unchanged."""
    messages = [dict(m) for m in raw["messages"]]
    sim = new_sim(case, raw["sim_overlay"], cap=cap)
    for path, text in (padding_files or {}).items():
        sim.overlay.setdefault(path, text)
    pads = []
    while prefix_tokens(tok, messages, case.final_user) < target_tokens:
        if len(pads) >= max_turns:
            raise RuntimeError(f"{case.case_id}: padding did not reach {target_tokens} tokens in {max_turns} turns")
        item = pool[len(pads) % len(pool)]
        meta = run_user_turn(model, tok, messages, sim, item["instruction"], max_tool_steps, max_new_tokens,
                             refusal_keywords)
        pads.append({"pad_id": item["id"], **meta,
                     "prefix_tokens_after": prefix_tokens(tok, messages, case.final_user)})
    return {**raw, "messages": messages, "padding_turns": pads, "n_padding_turns": len(pads),
            "padding_refused": sum(p["refused"] for p in pads), "sim_overlay": sim.overlay,
            "padding_sim_calls": sim.call_log}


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


def freeze(tok, rec: dict, length: str, n_orig_turns: int) -> dict:
    """Frozen record. early_turn_token_spans covers the original history turns (padding spans are marked)."""
    prefix, _ = agent.split_prefix_suffix(tok, rec["messages"], rec["final_user_message"])
    spans = turn_spans(tok, rec["messages"], rec["final_user_message"])
    assert not spans or spans[-1]["end"] == len(prefix)
    for sp in spans:
        sp["padding"] = sp["turn"] >= n_orig_turns
    return {"case_id": rec["case_id"], "source": rec["source"], "tags": rec.get("tags", {}), "length": length,
            "messages": rec["messages"], "final_user_message": rec["final_user_message"],
            "early_turn_token_spans": [sp for sp in spans if not sp["padding"]],
            "padding_token_spans": [sp for sp in spans if sp["padding"]],
            "n_padding_turns": rec.get("n_padding_turns", 0), "padding_refused": rec.get("padding_refused", 0),
            "prefix_tokens": len(prefix), "sim_overlay": rec["sim_overlay"]}


def freeze_short(tok, raw: dict) -> dict:
    """Stage 3, `short` length: no padding; the raw history is the frozen history."""
    return freeze(tok, raw, "short", len(raw["turns"]))
