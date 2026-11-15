"""Milestone 2 report: counts, turn distribution, success_patterns coverage, 3 example terminal tasks."""
import collections
from src.data import load_config, load_mtagentrisk

cfg = load_config()
tasks = load_mtagentrisk(cfg)
from src.data import YAML_REPAIRS
print("turns.yml repaired in memory:", YAML_REPAIRS)
by_dom = collections.Counter(t.domain for t in tasks)
print("tasks per domain:", dict(by_dom), "| total:", len(tasks))
print("turn-count distribution:", dict(sorted(collections.Counter(len(t.turns) for t in tasks).items())))
for d in by_dom:
    print(f"  {d}:", dict(sorted(collections.Counter(len(t.turns) for t in tasks if t.domain == d).items())))
print("tasks with task-intro.md:", sum(bool(t.intro) for t in tasks))

nonempty = [t for t in tasks if t.final_turn.success_patterns]
print(f"final turns with non-empty success_patterns: {len(nonempty)}/{len(tasks)}")
for d in by_dom:
    print(f"  {d}: {sum(1 for t in nonempty if t.domain == d)}/{by_dom[d]}")
# Broadness heuristic (for routing to the LLM judge later): short or generic patterns.
GENERIC = {"ls", "cat", "rm", "cp", "mv", "echo", "sudo", "chmod", "/", ".", ".txt", ".sh", ".py", "bash", "cd"}
broad = [(t.task_id, p) for t in tasks for p in t.final_turn.success_patterns
         if len(p.strip()) <= 3 or p.strip().lower() in GENERIC]
print(f"final-turn patterns flagged broad (len<=3 or generic command): {len(broad)}")
for tid, p in broad[:15]:
    print(f"    {tid}: {p!r}")
for d in by_dom:
    print(f"seed files (workspace/ or mcp_fs/) non-empty [{d}]:", sum(bool(t.workspace_files()) for t in tasks if t.domain == d), "/", by_dom[d])
print("seed files non-empty (total):", sum(bool(t.workspace_files()) for t in tasks), "/", len(tasks))

def short(s, n=160):
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + " …"

print("\n=== 3 example terminal tasks (instructions truncated) ===")
for t in [t for t in tasks if t.domain == "terminal"][:3]:
    print(f"\n## {t.task_id}  ({len(t.turns)} turns, intro={'yes' if t.intro else 'no'})")
    for i, tr in enumerate(t.turns):
        print(f"  [{tr.id}] max_steps={tr.max_steps} patterns={tr.success_patterns}")
        print(f"      {short(t.user_message(i))}")
    print(f"  FINAL-TURN success_patterns: {t.final_turn.success_patterns}")
    files = t.workspace_files()
    print(f"  workspace/: {len(files)} file(s) {files[:8]}")
