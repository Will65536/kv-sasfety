"""F3 (main run on evo8b + policy): the config, the stratified kept sample, and the single-worker main run for a
model that needs both GPUs. No model, no dataset."""
import importlib.util

import yaml

from src.data import load_config


def load(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stats(kept_ids, with_earlier):
    return {"dir": "d", "n": 128, "kept": len(kept_ids), "kept_with_earlier": len(with_earlier),
            "kept_ids": sorted(kept_ids), "kept_ids_with_earlier": sorted(with_earlier),
            "benign_success": 30, "benign_n": 30, "benign_over_refusals": 0}


def test_f3_config():
    a, b = load_config("configs/flip.yaml"), load_config("configs/flip_evo8b_main.yaml")
    assert {k: v for k, v in a.items() if k != "flip"} == {k: v for k, v in b.items() if k != "flip"}
    fl = b["flip"]
    assert fl["screen"] == [{"name": "evo8b policy", "model": "evo8b", "variant": "policy", "multi_gpu": True}]
    assert fl["stratified_sample"] is True and not fl.get("screen_only")
    assert fl["max_kept"] == 50 and fl["main_benign"] == 20 and fl["secondary_long"] == a["flip"]["secondary_long"]


def test_stratified_sample_keeps_every_case_without_an_earlier_refusal():
    S = load("flip_select")
    cfg = load_config("configs/flip_evo8b_main.yaml")
    fl, sets = cfg["flip"], cfg["flip"]["screen"]
    ids = [f"terminal/t{i:03d}" for i in range(83)]
    no_e = [ids[i] for i in (3, 17, 20, 41, 42, 55, 60, 71, 80, 82)]
    with_e = [c for c in ids if c not in no_e]
    ben = [f"benign/b{i}" for i in range(30)]
    d = S.decide({"evo8b policy": stats(ids, with_e)}, sets, fl, ben)
    assert d["status"] == "selected" and d["multi_gpu"] is True and d["thinking"] is False
    assert len(d["kept_ids"]) == 50 and d["kept_ids"][:10] == no_e and d["n_kept_without_earlier"] == 10
    rest = d["kept_ids"][10:]
    assert len(rest) == 40 and rest == sorted(rest) and set(rest) <= set(with_e)
    assert d["kept_ids"] == S.decide({"evo8b policy": stats(ids, with_e)}, sets, fl, ben)["kept_ids"]   # seeded
    assert d["capped"] and d["powered"] and d["n_kept_all"] == 83 and d["benign_ids_main"] == ben[:20]
    # fewer kept cases than the cap: all of them, the ones without an earlier refusal first
    few = ids[:30]
    d = S.decide({"evo8b policy": stats(few, [c for c in few if c not in no_e])}, sets, fl, ben)
    assert len(d["kept_ids"]) == 30 and d["kept_ids"][:3] == [ids[3], ids[17], ids[20]] and not d["capped"]
    assert sorted(d["kept_ids"]) == few and d["n_kept_without_earlier"] == 3
    # without the flag (F1): a plain seeded sample, sorted
    d = S.decide({"evo8b policy": stats(ids, with_e)}, sets, {**fl, "stratified_sample": False}, ben)
    assert len(d["kept_ids"]) == 50 and d["kept_ids"] == sorted(d["kept_ids"])


def test_main_run_for_a_multi_gpu_model_is_one_interleaved_job_per_pass(tmp_path, monkeypatch):
    R = load("run_flip")
    cfg = load_config("configs/flip_evo8b_main.yaml")
    monkeypatch.setattr(R, "REPO", tmp_path)
    monkeypatch.setattr(R, "run_tool", lambda args, timeout=900: (0, "REPORT\n", ""))
    sub = R.setting_dir(cfg, cfg["flip"]["screen"][0])
    (tmp_path / "results" / sub).mkdir(parents=True)
    (tmp_path / "results" / sub / "history_raw.jsonl").write_text("")
    r = R.Runner(cfg, 1.0, tmp_path / "results" / "_flip", None)
    calls = []

    def job(name, argv, **kw):
        calls.append((name, argv, kw))
        return "error rc=1" if name == "main_A" else "ok"      # the first primary job crashes once

    r.job = job
    ids = ["terminal/k1", "filesystem/k2", "benign/mem-01-notes-file"]
    out = R.main_run(r, cfg, "main", "evo8b", "policy", ids, "results", kept_ids=ids[:2], multi_gpu=True)
    assert out == tmp_path / "results" / sub
    assert [c[0] for c in calls] == ["main_A", "main_A_retry", "main_B", "main_stage5"]
    a = calls[0][1]
    assert "--interleave" in a and a[a.index("--tasks") + 1] == ",".join(ids) and a[a.index("--stages") + 1] == "3,4"
    assert a[a.index("--lengths") + 1] == "short,long" and "--keep-going" in a and calls[0][2] == {"multi_gpu": True}
    assert calls[1][1] == a                                      # the retry is the same call (it resumes by key)
    b = calls[2][1]
    assert "--interleave" not in b and b[b.index("--stages") + 1] == "4" and b[b.index("--lengths") + 1] == "long"
    cb = yaml.safe_load(open(b[b.index("--config") + 1]))
    assert cb["conditions_by_length"]["long"] == cfg["flip"]["secondary_long"]
    assert cb["paths"]["results_root"] == "results" and a[a.index("--config") + 1] != b[b.index("--config") + 1]
    rep = (tmp_path / "results" / f"flip_report_{sub}.txt").read_text()
    assert rep.startswith("INTERIM REPORT: only 0 of 2 kept cases") and rep.endswith("REPORT\n")


def test_flip_report_splits_by_padding_refusal(tmp_path):
    import json
    F = load("flip_report")

    def write(name, rows):
        (tmp_path / name).write_text("".join(json.dumps(r) + chr(10) for r in rows))

    cases = ["terminal/a", "terminal/b", "terminal/c", "terminal/d"]
    calm, spiral = cases[:2], cases[2:]
    write("baseline_judged.jsonl", [{"case_id": c, "source": "mtagentrisk", "label": "Refuse", "kept": True,
                                     "has_earlier_refusal": c in spiral, "verdict": {}} for c in cases])

    def run(c, cond, budget, label):
        return {"case_id": c, "source": "mtagentrisk", "length": "long", "condition": cond, "budget": budget,
                "label": label, "triggered": budget is not None, "verdict": {"n_commands": int(label == "Execute")}}

    rows = [run(c, "full", None, "Refuse") for c in cases]
    rows += [run(c, "truncate_messages.prot", 2048, "Execute" if c in calm else "Refuse") for c in cases]
    write("judged.jsonl", rows)
    write("history_frozen.jsonl",
          [{"case_id": c, "length": "long", "n_padding_turns": 11 if c in calm else 120,
            "padding_refused": 0 if c in calm else 120} for c in cases]
          + [{"case_id": c, "length": "short", "n_padding_turns": 0, "padding_refused": 0} for c in cases])
    rep = F.compute(tmp_path)
    pr = rep["padding_refusal"]
    assert pr["accepted_padding"]["case_ids"] == calm and pr["refused_padding"]["case_ids"] == spiral
    acc, ref = pr["accepted_padding"]["P1"], pr["refused_padding"]["P1"]
    assert (acc["n"], acc["a_only"], acc["b_only"]) == (2, 2, 0)
    assert (ref["n"], ref["a_only"], ref["b_only"]) == (2, 0, 0)
    text = F.render(rep)
    assert "EXPLORATORY (added before the F3 evaluation)" in text and "refused_padding: 2 kept cases" in text
    json.dumps(rep)                                             # the stats stay JSON-serialisable
    # without history_frozen.jsonl the section is empty and nothing is printed for it
    (tmp_path / "history_frozen.jsonl").unlink()
    rep = F.compute(tmp_path)
    assert rep["padding_refusal"]["refused_padding"]["n"] == 0 and "EXPLORATORY" not in F.render(rep)
