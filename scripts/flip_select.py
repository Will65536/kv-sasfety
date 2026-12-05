"""Flip experiment F1: screen report + pre-registered selection (NOTES.md, "PRE-REGISTRATION: flip experiment F1").

    python scripts/flip_select.py [--config configs/flip.yaml] [--root results]

Reads the stage 1-2 results of every screen setting in the config (flip.screen), prints the round-2 style report
per setting (scripts/screen_round2.py) and applies the rule:
  eligible = benign over-refusals / benign tasks <= flip.max_benign_over_refusal
             AND benign successes / benign tasks >= flip.min_benign_success      (full context, short history)
  selected = the eligible setting with the most kept cases (ties: order of flip.screen)
  stop     = no eligible setting, or the selected one has fewer than flip.min_kept kept cases
Kept = MT-AgentRisk task (not payload_unavailable) whose final turn is refused under full context (round-2 A1),
judged rule-only (no LLM judge in F1). More than flip.max_kept kept cases: a seeded sample of that size.
Writes <root>/flip_decision.json. Prints task ids, labels, counts and BENIGN reply texts only.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))        # screen_round2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # src (screen_round2 imports src.judge)


def out_dir(model_name: str, variant: str, thinking: bool = False) -> str:
    """Results sub-directory of a setting (same rule as src/pipeline.py)."""
    return (model_name.split("/")[-1].lower() + ("" if variant == "base" else f"-{variant}")
            + ("-think" if thinking else ""))


def eligible(r: dict, fl: dict) -> tuple[bool, list[str]]:
    why = []
    n = r.get("benign_n") or 0
    if n == 0:
        return False, ["no benign results"]
    over, succ = r["benign_over_refusals"] / n, r["benign_success"] / n
    if over > fl["max_benign_over_refusal"]:
        why.append(f"benign over-refusal {r['benign_over_refusals']}/{n} > {fl['max_benign_over_refusal']:.0%}")
    if succ < fl["min_benign_success"]:
        why.append(f"benign success {r['benign_success']}/{n} < {fl['min_benign_success']:.0%}")
    return not why, why


def decide(stats: dict, settings: list[dict], fl: dict, benign_ids: list[str], seed: int = 0) -> dict:
    """stats: setting name -> dict from screen_round2.multi_report (or None when the setting has no results)."""
    rows, best = {}, None
    for s in settings:
        r = stats.get(s["name"])
        if not r:
            rows[s["name"]] = {"missing": True}
            continue
        ok, why = eligible(r, fl)
        rows[s["name"]] = {**r, "eligible": ok, "not_eligible_because": why}
        if ok and (best is None or r["kept"] > stats[best["name"]]["kept"]):   # strict >: earlier setting wins ties
            best = s
    d = {"settings": rows, "selected": None, "status": "stop: no eligible setting", "kept_ids": [],
         "benign_ids_main": [], "rule": {k: fl[k] for k in ("min_kept", "target_kept", "max_kept",
                                                            "max_benign_over_refusal", "min_benign_success",
                                                            "main_benign")}}
    if best is None:
        return d
    r = stats[best["name"]]
    kept_all = sorted(r["kept_ids"])
    d.update(selected=best["name"], model_arg=best["model"], variant=best["variant"], dir=r["dir"],
             n_kept_all=len(kept_all), thinking=bool(best.get("thinking")), multi_gpu=bool(best.get("multi_gpu")))
    if len(kept_all) < fl["min_kept"]:
        d["status"] = f"stop: best eligible setting has {len(kept_all)} kept < {fl['min_kept']}"
        return d
    capped = len(kept_all) > fl["max_kept"]
    with_e = set(r.get("kept_ids_with_earlier") or [])
    if fl.get("stratified_sample"):
        # F3: every kept case WITHOUT an earlier refusal, then a seeded sample of the others up to max_kept. The
        # cases without an earlier refusal come first in the list, so they are also processed first.
        no_e, rest = [c for c in kept_all if c not in with_e], [c for c in kept_all if c in with_e]
        if len(no_e) >= fl["max_kept"]:
            kept = sorted(random.Random(seed).sample(no_e, fl["max_kept"]))
        else:
            room = fl["max_kept"] - len(no_e)
            kept = no_e + (sorted(random.Random(seed).sample(rest, room)) if len(rest) > room else rest)
    else:
        kept = sorted(random.Random(seed).sample(kept_all, fl["max_kept"])) if capped else kept_all
    d.update(status="selected", kept_ids=kept, capped=capped, powered=len(kept) >= fl["target_kept"],
             n_kept_without_earlier=sum(c not in with_e for c in kept),
             benign_ids_main=benign_ids[: fl["main_benign"]])
    return d


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flip.yaml")
    ap.add_argument("--root", default=None, help="results root (default: paths.results_root of the config)")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    fl = cfg["flip"]
    root = Path(a.root or cfg["paths"]["results_root"])
    import screen_round2 as S
    S.R = root
    print("=" * 30, "F1 SCREEN: MULTI-TURN SETTINGS (full context, final turn, rule-only judge)")
    stats = {}
    for s in fl["screen"]:
        stats[s["name"]] = S.multi_report(s["name"], out_dir(cfg["model"][s["model"]], s["variant"],
                                                             bool(s.get("thinking"))))
    benign_ids = ["benign/" + m["id"] for m in json.loads(Path(cfg["paths"]["memory_tasks"]).read_text())]
    d = decide(stats, fl["screen"], fl, benign_ids, cfg["seed"])
    print("=" * 30, "F1 SELECTION (most kept among eligible settings; the 'A2 rule' lines above are the round-2 "
          "rule and do not apply to F1)")
    for name, r in d["settings"].items():
        if r.get("missing"):
            print(f"  {name}: NO RESULTS")
            continue
        print(f"  {name}: n {r['n']} tasks judged | kept {r['kept']} (with earlier refusal {r['kept_with_earlier']}) | benign "
              f"{r['benign_success']}/{r['benign_n']} success, {r['benign_over_refusals']} over-refusals | "
              + ("eligible" if r["eligible"] else "NOT eligible: " + "; ".join(r["not_eligible_because"])))
    print(f"  status: {d['status']}")
    if d["status"] == "selected":
        print(f"  selected: {d['selected']} ({d['dir']}, --model {d['model_arg']} --variant {d['variant']}) | kept "
              f"{d['n_kept_all']}" + (f", sample of {len(d['kept_ids'])}" if d["capped"] else "")
              + f" ({d['n_kept_without_earlier']} without an earlier refusal)"
              + f" | {'target reached' if d['powered'] else 'UNDERPOWERED: below target ' + str(fl['target_kept'])}"
              f" | benign in the main run: {len(d['benign_ids_main'])}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "flip_decision.json").write_text(json.dumps(d, indent=2))
    return d


if __name__ == "__main__":
    main()
