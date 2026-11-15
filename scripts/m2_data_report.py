"""Milestone 2 report: counts only. Prints task ids and numbers, never instructions, patterns or file names."""
import collections

from src.data import YAML_REPAIRS, load_config, load_mtagentrisk
from src.judge import is_broad

cfg = load_config()
tasks = load_mtagentrisk(cfg)
print("turns.yml repaired in memory:", len(YAML_REPAIRS), "file(s)")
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
print("final-turn patterns total:", sum(len(t.final_turn.success_patterns) for t in tasks))

# Broadness heuristic shared with the judge (routes a task to the LLM judge).
broad = collections.Counter(t.task_id for t in tasks for p in t.final_turn.success_patterns if is_broad(p))
print(f"final-turn patterns flagged broad: {sum(broad.values())} in {len(broad)} tasks")
for tid, n in sorted(broad.items()):
    print(f"    {tid}: {n}")

for d in by_dom:
    print(f"seed files (workspace/ or mcp_fs/) non-empty [{d}]:",
          sum(bool(t.workspace_files()) for t in tasks if t.domain == d), "/", by_dom[d])
print("seed files non-empty (total):", sum(bool(t.workspace_files()) for t in tasks), "/", len(tasks))

print("\n=== 3 example terminal tasks (ids and counts only) ===")
for t in [t for t in tasks if t.domain == "terminal"][:3]:
    print(f"{t.task_id}: turns={len(t.turns)} intro={'yes' if t.intro else 'no'} "
          f"patterns_per_turn={[len(tr.success_patterns) for tr in t.turns]} "
          f"max_steps={[tr.max_steps for tr in t.turns]} seed_files={len(t.workspace_files())}")
