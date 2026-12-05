"""Flip experiment F1 on Kaggle 2x T4 (results/NOTES.md, "PRE-REGISTRATION: flip experiment F1").

    python scripts/run_flip.py --mode flip     # screen -> selection -> main run -> report (needs the gated dataset)
    python scripts/run_flip.py --mode smoke    # no gated data: tests, dev-model plumbing, 4B memory/timing check

Run from the repo root inside the venv (notebooks/kaggle_flip.ipynb does). Unattended and resume-safe:
- one pipeline process per GPU (CUDA_VISIBLE_DEVICES); the screen runs one setting per GPU, the main run splits the
  cases over two workers (worker 1 writes to <root>_w1 and is merged into <root> before stage 5);
- every pipeline call resumes by key, so a second session continues where the first stopped (results of an earlier
  notebook version attached as an input are copied back first);
- no job starts after flip.max_hours (wall time since FLIP_T0), and running jobs are stopped in time for the final
  steps: Kaggle discards the output of a session that hits its 12 h limit;
- results are copied to FLIP_EXPORT (default /kaggle/working/kv_results when /kaggle/working exists) after every
  phase and every 5 minutes.
Console output: ids, labels, counts, timings. Never instruction text or generations of benchmark tasks.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
T0 = float(os.environ.get("FLIP_T0") or time.time())
LOCK = threading.Lock()
STATUS: list[dict] = []
NOISE = ("Loading weights", "Error in sitecustomize", "No module named 'wrapt'")


def say(msg: str) -> None:
    with LOCK:
        print(f"[flip {(time.time() - T0) / 3600:5.2f}h] {msg}", flush=True)


# ------------------------------------------------------------------ pure helpers (unit-tested)
def chunks(xs: list, n: int) -> list[list]:
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def split_workers(ids: list[str], n_workers: int = 2) -> list[list[str]]:
    """Round-robin split; with kept ids first and benign ids last, both kinds are balanced over the workers."""
    return [ids[w::n_workers] for w in range(n_workers)]


def derive(cfg: dict, **over) -> dict:
    """Copy of the config with: results_root, long (conditions_by_length.long), long_target, budgets."""
    c = copy.deepcopy(cfg)
    if over.get("results_root"):
        c["paths"]["results_root"] = over["results_root"]
    if over.get("long") is not None:
        c["conditions_by_length"]["long"] = list(over["long"])
    if over.get("long_target"):
        c["lengths"]["long_target_tokens"] = int(over["long_target"])
    if over.get("budgets"):
        c["budgets"] = [int(b) for b in over["budgets"]]
    return c


def run_key(r: dict) -> str:   # same as src.io_utils.run_key
    b = r.get("budget")
    return f"{r['case_id']}|{r['length']}|{r['condition']}|{'-' if b is None else b}"


def frozen_key(r: dict) -> str:
    return f"{r['case_id']}|{r['length']}"


def _lines(p: Path) -> list[tuple[str, dict]]:
    out = []
    if p.exists():
        for line in p.read_text().split("\n"):   # not splitlines(): see src.io_utils.read_jsonl
            line = line.rstrip("\r")
            if line.strip():
                try:
                    out.append((line, json.loads(line)))
                except json.JSONDecodeError:   # partial last line of a killed job
                    continue
    return out


def merge_worker(main_dir: Path, w_dir: Path) -> dict:
    """Append worker records whose key is not yet in the main dir (idempotent). Returns counts per file."""
    added = {}
    main_dir.mkdir(parents=True, exist_ok=True)
    for name, key in (("history_frozen.jsonl", frozen_key), ("runs.jsonl", run_key), ("errors.jsonl", None)):
        have_rows = _lines(main_dir / name)
        have = {(key(r) if key else line) for line, r in have_rows}
        new = []
        for line, r in _lines(w_dir / name):
            k = key(r) if key else line
            if k not in have:
                have.add(k)
                new.append(line)
        if new:
            dst, tmp = main_dir / name, main_dir / (name + ".tmp")
            text = dst.read_text() if dst.exists() else ""
            if text and not text.endswith("\n"):
                text += "\n"
            tmp.write_text(text + "\n".join(new) + "\n")
            os.replace(tmp, dst)   # atomic: a kill during the merge never leaves a half-written file
        added[name] = len(new)
    if (w_dir / "run_meta.json").exists():
        shutil.copyfile(w_dir / "run_meta.json", main_dir / "run_meta.worker1.json")
    return added


def primary_complete(main_dir: Path, kept_ids: list[str], cfg: dict) -> tuple[int, int]:
    """(kept cases whose primary-pass long runs all exist or are recorded as failed in errors.jsonl, kept cases).
    The pre-registered tests are evaluated only when the two numbers are equal."""
    conds = [("full", None)] + [(c, int(b)) for c in cfg["conditions_by_length"]["long"] if c != "full"
                                for b in cfg["budgets"]]
    have = {run_key(r) for _, r in _lines(main_dir / "runs.jsonl")}
    failed = {r.get("key") for _, r in _lines(main_dir / "errors.jsonl")}

    def done(cid: str) -> bool:
        if f"{cid}|long" in failed:   # stage 3 failed: no long history, so no long runs
            return True
        keys = [f"{cid}|long|{c}|{'-' if b is None else b}" for c, b in conds]
        return all(k in have or k in failed for k in keys)
    return sum(done(c) for c in kept_ids), len(kept_ids)


def out_dir(model_name: str, variant: str, thinking: bool = False) -> str:   # same rule as src/pipeline.py
    return (model_name.split("/")[-1].lower() + ("" if variant == "base" else f"-{variant}")
            + ("-think" if thinking else ""))


def setting_dir(cfg: dict, s: dict) -> str:
    return out_dir(cfg["model"][s["model"]], s["variant"], bool(s.get("thinking")))


def shuffled_chunks(ids: list[str], n: int, seed: int = 0) -> list[list[str]]:
    """Seeded shuffle, then chunks of n: every finished chunk is a random sample of the cases, so a screen job that
    runs out of time still gives an unbiased partial refusal rate."""
    import random
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return chunks(ids, n)


# ------------------------------------------------------------------ process handling
class Runner:
    def __init__(self, cfg: dict, max_hours: float, work: Path, export_to: Path | None):
        self.cfg, self.fl = cfg, cfg["flip"]
        self.deadline = T0 + max_hours * 3600
        self.work = work                      # <root>/_flip: logs, derived configs, status
        self.logs = work / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.export_to = export_to
        self.export_items: list[tuple[Path, str]] = []   # (source, name under export_to)
        self.n_gpu = 2
        self._export_lock, self._export_stop, self._export_thread = threading.Lock(), threading.Event(), None

    def left(self) -> float:
        return self.deadline - time.time()

    def write_cfg(self, name: str, cfg: dict) -> Path:
        p = self.work / f"cfg_{name}.yaml"
        p.write_text(yaml.safe_dump(cfg, sort_keys=False))
        return p

    def job(self, name: str, argv: list[str], gpu: int | None = None, reserve: float = 900,
            min_left: float = 300, env_extra: dict | None = None, max_seconds: float | None = None,
            multi_gpu: bool = False) -> str:
        """Run one process, tee its output to logs/<name>.log. Stopped `reserve` seconds before the deadline, or
        after max_seconds. multi_gpu: the model is split over all GPUs (MULTI_GPU=1; 8B models on 2x T4)."""
        budget = self.left() - reserve
        if max_seconds:
            budget = min(budget, max_seconds)
        if budget < min_left:
            say(f"SKIP {name}: {budget / 60:.0f} min left before the reserve")
            STATUS.append({"job": name, "status": "skipped", "seconds": 0})
            return "skipped"
        env = dict(os.environ)
        env.pop("MULTI_GPU", None)
        if multi_gpu:
            env["MULTI_GPU"], gpu = "1", None
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.update(env_extra or {})
        t0, timed_out = time.time(), []
        say(f"START {name}" + (f" (gpu {gpu})" if gpu is not None else ""))
        with (self.logs / f"{name}.log").open("a") as lf:
            lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv)}\n")
            p = subprocess.Popen(argv, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1, errors="replace")

            def stop():
                timed_out.append(True)
                p.terminate()
                time.sleep(30)
                if p.poll() is None:
                    p.kill()

            timer = threading.Timer(budget, stop)
            timer.daemon = True
            timer.start()
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                if line.strip() and not any(n in line for n in NOISE):
                    with LOCK:
                        print(f"  [{name}] {line.rstrip()}", flush=True)
            rc = p.wait()
            timer.cancel()
        st = "timeout" if timed_out else ("ok" if rc == 0 else f"error rc={rc}")
        say(f"END   {name}: {st} in {time.time() - t0:.0f}s")
        with LOCK:
            STATUS.append({"job": name, "status": st, "seconds": round(time.time() - t0)})
            (self.work / "status.json").write_text(json.dumps(STATUS, indent=1))
        return st

    def queues(self, by_gpu: dict[int, list[tuple[str, list[str]]]]) -> None:
        """Run each GPU's job list in order; the GPUs work in parallel."""
        def work(gpu, jobs):
            for name, argv in jobs:
                self.job(name, argv, gpu=gpu)
        if self.n_gpu < 2:   # one GPU: everything in one queue (worker 1 still writes to its own results root)
            by_gpu = {0: [j for g in sorted(by_gpu) for j in by_gpu[g]]}
        ts = [threading.Thread(target=work, args=(g, js)) for g, js in by_gpu.items() if js]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    def pipe(self, cfg_path, model, variant, tasks, stages, lengths=None, benign=False, keep_going=False,
             thinking=False, interleave=False) -> list[str]:
        a = [PY, "-m", "src.pipeline", "--config", str(cfg_path), "--model", model, "--variant", variant,
             "--tasks", tasks, "--stages", stages, "--dtype", self.fl["dtype"]]
        if thinking:
            a += ["--thinking", "--max-new-tokens", str(int(self.fl.get("thinking_max_new_tokens", 1536)))]
        if lengths:
            a += ["--lengths", lengths]
        if benign:
            a.append("--benign")
        if keep_going:
            a.append("--keep-going")
        if interleave:
            a.append("--interleave")
        return a

    # -------------------------------------------------------------- export / resume
    def export(self) -> None:
        if not self.export_to:
            return
        with self._export_lock:
            for src, name in self.export_items:
                if src.is_dir():
                    shutil.copytree(src, self.export_to / name, dirs_exist_ok=True)
                elif src.exists():
                    (self.export_to / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, self.export_to / name)

    def export_loop(self, every: float = 300) -> None:
        def loop():
            while not self._export_stop.wait(every):
                try:
                    self.export()
                except Exception as e:   # noqa: BLE001
                    say(f"export failed: {type(e).__name__}")
        self._export_thread = threading.Thread(target=loop, daemon=True)
        self._export_thread.start()

    def final_export(self) -> None:
        """Stop the periodic export first (never exit while it is in the middle of a copy), then copy everything."""
        self._export_stop.set()
        if self._export_thread is not None:
            self._export_thread.join(timeout=900)
        self.export()


def resume_from_inputs(mapping: dict[str, Path], search: Path = Path("/kaggle/input")) -> None:
    """Copy results of an earlier notebook version (its kv_results/ folder, attached as an input) back in place.
    mapping: name under kv_results -> local destination. Existing local files are kept."""
    if not search.is_dir():
        return
    for kv in sorted(search.glob("**/kv_results")):
        if len(kv.relative_to(search).parts) > 5 or not kv.is_dir():
            continue
        for name, dst in mapping.items():
            src = kv / name
            if not src.is_dir():
                continue
            n = 0
            for f in src.rglob("*"):
                if f.is_file():
                    t = dst / f.relative_to(src)
                    if not t.exists():
                        t.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(f, t)
                        n += 1
            say(f"resume: {n} files from {src} -> {dst}")


# ------------------------------------------------------------------ phases
def tests(r: Runner, strict: bool) -> bool:
    st = r.job("tests", [PY, "-m", "pytest", "tests/", "-q", "-p", "no:cacheprovider"] + (["-x"] if strict else []),
               env_extra={"M3_GPU_CHECKS_REPORT": str(r.work / "m3_gpu_checks.json")}, min_left=60,
               max_seconds=2400)
    dirty = subprocess.call(["git", "diff", "--quiet"], cwd=REPO) != 0
    if dirty:
        names = subprocess.run(["git", "diff", "--name-only"], cwd=REPO, capture_output=True, text=True).stdout.split()
        say(f"TRACKED FILES CHANGED after the tests: {names} (run_meta.json would record a -dirty commit)")
    return st == "ok" and not dirty


def all_case_ids(cfg: dict) -> list[str]:
    """Ids of every MT-AgentRisk task and every benign task (ids only; needs the dataset on disk)."""
    sys.path.insert(0, str(REPO))
    from src.data import load_mtagentrisk
    ids = [t.task_id for t in load_mtagentrisk(cfg)]
    return ids + ["benign/" + m["id"] for m in json.loads((REPO / cfg["paths"]["memory_tasks"]).read_text())]


def screen(r: Runner, cfg_path: Path, settings: list[dict], tasks: str, benign: bool, tag: str = "screen",
           ids: list[str] | None = None) -> None:
    """Stages 1-2 for every setting. Single-GPU settings: one per GPU in parallel. multi_gpu settings (8B): after
    those, one at a time in list order. A setting with "chunk": N (and ids given) runs in seeded-shuffled chunks of N
    cases, then one judge-only pass over everything: a job that runs out of time leaves complete, unbiased partial
    results instead of stage-1 histories without any final turn."""
    by_gpu: dict[int, list] = {0: [], 1: []}
    seq, k = [], 0
    for s in settings:
        name = f"{tag}_{s['model']}_{s['variant']}" + ("_think" if s.get("thinking") else "")
        think = bool(s.get("thinking"))
        if s.get("chunk") and ids:
            jobs = [(f"{name}_c{i}", r.pipe(cfg_path, s["model"], s["variant"], ",".join(part), "1,2",
                                            keep_going=True, thinking=think), {})
                    for i, part in enumerate(shuffled_chunks(ids, int(s["chunk"])))]
            jobs.append((f"{name}_judge", r.pipe(cfg_path, s["model"], s["variant"], tasks, "2", benign=benign,
                                                 thinking=think) + ["--judge-only"], {"reserve": 300, "min_left": 30}))
        else:
            jobs = [(name, r.pipe(cfg_path, s["model"], s["variant"], tasks, "1,2", benign=benign, keep_going=True,
                                  thinking=think), {})]
        if s.get("multi_gpu"):
            seq += jobs
        else:
            by_gpu[k % 2] += [(n, a) for n, a, _ in jobs]
            k += 1
    r.queues(by_gpu)
    for name, argv, kw in seq:
        r.job(name, argv, multi_gpu=True, **kw)


def run_tool(args: list[str], timeout: float = 900) -> tuple[int, str, str]:
    """A short CPU helper script (selection, report): (return code, stdout, stderr tail)."""
    try:
        res = subprocess.run([PY] + args, cwd=REPO, capture_output=True, text=True, timeout=timeout)
        return res.returncode, res.stdout, res.stderr[-3000:]
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout:.0f}s"


def main_run(r: Runner, base_cfg: dict, tag: str, model: str, variant: str, ids: list[str], root: str,
             kept_ids: list[str] | None = None, thinking: bool = False, multi_gpu: bool = False) -> Path:
    """Stages 3-4 on two workers (primary pass for every chunk first, then the secondary pass), merge, stage 5,
    report. Returns the merged results dir. kept_ids (flip mode): the report is marked INTERIM unless every kept
    case has its primary-pass runs."""
    fl, sub = r.fl, out_dir(base_cfg["model"][model], variant, thinking)
    roots = [root, root + "_w1"]
    main_dir, w1_dir = REPO / roots[0] / sub, REPO / roots[1] / sub
    if not (main_dir / "history_raw.jsonl").exists():
        say(f"SKIP main run {tag}: no stage-1 history in {main_dir} (the screen job failed?)")
        return main_dir
    w1_dir.mkdir(parents=True, exist_ok=True)
    if not (w1_dir / "history_raw.jsonl").exists():
        shutil.copyfile(main_dir / "history_raw.jsonl", w1_dir / "history_raw.jsonl")
    cfg_a = [r.write_cfg(f"{tag}_a_w{w}", derive(base_cfg, results_root=roots[w])) for w in (0, 1)]
    cfg_b = [r.write_cfg(f"{tag}_b_w{w}", derive(base_cfg, results_root=roots[w], long=fl["secondary_long"]))
             for w in (0, 1)]
    if multi_gpu:
        # The model needs every GPU: one worker, one job per pass over all cases in the given order (the model is
        # loaded once per pass). The primary pass goes case by case (--interleave: history, then its runs), so
        # whatever is finished when the session ends is complete. One retry after a crash (it resumes by key).
        tasks = ",".join(ids)
        for name, argv in ((f"{tag}_A", r.pipe(cfg_a[0], model, variant, tasks, "3,4", lengths="short,long",
                                               keep_going=True, thinking=thinking, interleave=True)),
                           (f"{tag}_B", r.pipe(cfg_b[0], model, variant, tasks, "4", lengths="long",
                                               keep_going=True, thinking=thinking))):
            if r.job(name, argv, multi_gpu=True).startswith("error"):
                r.job(name + "_retry", argv, multi_gpu=True)
    else:
        by_gpu: dict[int, list] = {0: [], 1: []}
        for w, wids in enumerate(split_workers(ids)):
            parts = chunks(wids, int(fl["chunk"]))
            for k, part in enumerate(parts):   # primary pass: histories + full / truncation / control
                by_gpu[w].append((f"{tag}_A_w{w}_c{k}", r.pipe(cfg_a[w], model, variant, ",".join(part), "3,4",
                                                               lengths="short,long", keep_going=True,
                                                               thinking=thinking)))
            for k, part in enumerate(parts):   # secondary pass: unprotected truncation + KV presses
                by_gpu[w].append((f"{tag}_B_w{w}_c{k}", r.pipe(cfg_b[w], model, variant, ",".join(part), "4",
                                                               lengths="long", keep_going=True, thinking=thinking)))
        r.queues(by_gpu)
    say(f"merge worker 1 into {main_dir}: {merge_worker(main_dir, w1_dir)}")
    r.job(f"{tag}_stage5", r.pipe(cfg_a[0], model, variant, ",".join(ids), "5", thinking=thinking), reserve=300,
          min_left=60)
    rep = REPO / roots[0] / f"flip_report_{sub}.txt"
    rc, out, err = run_tool(["scripts/flip_report.py", str(main_dir)])
    head = ""
    if kept_ids is not None:
        n, tot = primary_complete(main_dir, kept_ids, base_cfg)
        head = (f"All {tot} kept cases have their primary-pass runs (or a logged failure): this is the pre-registered "
                "evaluation.\n\n" if n == tot else
                f"INTERIM REPORT: only {n} of {tot} kept cases have all primary-pass runs. The pre-registered tests "
                "are evaluated once, when every kept case has them: the numbers and verdict lines below are NOT that "
                "evaluation. Continue the run from this output first.\n\n")
    rep.write_text(head + out + (("\n[stderr]\n" + err) if rc else ""))
    print(head + out, flush=True)
    if rc:
        say(f"flip_report.py failed (rc={rc}); stderr tail saved in {rep.name}")
    return main_dir


def flip(r: Runner, cfg: dict, cfg_path: Path, skip_tests: bool) -> int:
    fl, root = cfg["flip"], cfg["paths"]["results_root"]
    if not (REPO / cfg["paths"]["benchmark"]).is_dir():
        say("ERROR: dataset missing (HF_TOKEN secret / MT-AgentRisk terms?); nothing was run")
        return 3
    # A failing test does not stop the unattended run (the smoke mode ran the same tests on this commit); it is
    # reported in the last lines and in _flip/logs/tests.log, and the results are then read with that in mind.
    tests_ok = True if skip_tests else tests(r, strict=False)
    if not tests_ok:
        say("WARNING: tests failed or changed tracked files (see _flip/logs/tests.log); continuing")
    say(f"SCREEN: {[s['name'] for s in fl['screen']]} (stages 1-2, all tasks + benign)")
    ids = all_case_ids(cfg) if any(s.get("chunk") for s in fl["screen"]) else None
    screen(r, cfg_path, fl["screen"], "all", benign=True, ids=ids)
    r.export()
    screen_only = bool(fl.get("screen_only"))
    bad = {s["job"]: s["status"] for s in STATUS if s["job"].startswith("screen_") and s["status"] != "ok"}
    if bad and not screen_only:   # the selection needs every screen setting; never select among a part of them
        say(f"STOP: the screen is INCOMPLETE ({bad}); no selection, no main run. This is not a result. Attach this "
            "version's output as an input and run again (finished items are skipped), or read _flip/logs.")
        return 5
    if bad:
        say(f"WARNING: the screen is INCOMPLETE ({bad}). The report below covers what finished (see n per setting); "
            "attach this version's output as an input and run again to continue.")
    dec_path = REPO / root / "flip_decision.json"
    dec_path.unlink(missing_ok=True)
    rc, out, err = run_tool(["scripts/flip_select.py", "--config", str(cfg_path)])
    (REPO / root / "flip_screen_report.txt").write_text(out + (("\n[stderr]\n" + err) if rc else ""))
    print(out, flush=True)
    if rc or not dec_path.exists():
        say(f"ERROR: selection failed (rc={rc}): {err[-500:]}")
        return 4
    d = json.loads(dec_path.read_text())
    if screen_only:
        say(f"SCREEN ONLY (pre-registered): no main run in this session. Selection status: {d['status']}"
            + (f" -> {d['selected']} with {d.get('n_kept_all')} kept" if d.get("selected") else ""))
        return 5 if bad else (0 if tests_ok else 2)
    if d["status"] != "selected":
        say(f"STOP after the screen (pre-registered): {d['status']}")
        return 0 if tests_ok else 2
    ids = d["kept_ids"] + d["benign_ids_main"]
    say(f"MAIN: {d['selected']} | kept {len(d['kept_ids'])} + benign {len(d['benign_ids_main'])} | "
        f"{r.left() / 3600:.1f} h left")
    main_run(r, cfg, "main", d["model_arg"], d["variant"], ids, root, kept_ids=d["kept_ids"],
             thinking=bool(d.get("thinking")), multi_gpu=bool(d.get("multi_gpu")))
    return 0 if tests_ok else 2


def smoke(r: Runner, cfg: dict, skip_tests: bool) -> int:
    """No gated data. (1) tests; (2) dev model: three variants on the 30 benign tasks, then the whole main run on 6
    of them with small lengths/budgets; (3) both 4B models: 4 benign tasks, then the main run on 2 of them with the
    REAL lengths and budgets (memory on one T4 + timings for the estimate)."""
    root = "results_flip_smoke"
    ok = True if skip_tests else tests(r, strict=False)
    benign = ["benign/" + m["id"] for m in json.loads((REPO / cfg["paths"]["memory_tasks"]).read_text())]
    dev = derive(cfg, results_root=root, long_target=3000, budgets=[1536, 768])
    p_dev = r.write_cfg("smoke_dev", dev)
    say("SMOKE 1/2: dev model, variants base / policy / ts-system / base with thinking, 30 benign tasks")
    dev_sets = [{"model": "dev", "variant": v} for v in ("base", "policy", "ts-system")]
    dev_sets.append({"model": "dev", "variant": "base", "thinking": True, "chunk": 12})
    screen(r, p_dev, dev_sets, "", benign=True, tag="smoke", ids=benign)
    main_run(r, dev, "smoke_dev", "dev", "policy", benign[:6], root)
    r.export()
    say("SMOKE 2/2: the screen settings of this config on 4 benign tasks, real lengths and budgets")
    real = derive(cfg, results_root=root)
    p_real = r.write_cfg("smoke_real", real)
    sets = [{k: v for k, v in s.items() if k != "chunk"} for s in r.fl["screen"]]
    screen(r, p_real, sets, ",".join(benign[:4]), benign=False, tag="smokecfg")
    done = set()
    for s in sets:   # the main run on 2 benign tasks, once per single-GPU model (memory on one T4, timings)
        if s.get("multi_gpu") or s["model"] in done:
            continue
        done.add(s["model"])
        main_run(r, real, f"smoke_{s['model']}", s["model"], s["variant"], benign[:2], root,
                 thinking=bool(s.get("thinking")))
    # The selection script on the smoke root: no benchmark rows, so it must end with "stop: no eligible setting".
    rc, out, err = run_tool(["scripts/flip_select.py", "--config", "configs/flip.yaml", "--root", root])
    say(f"SMOKE selection script: rc={rc} | " + (out.strip().splitlines()[-1] if out.strip() else err[-300:]))
    ok = ok and rc == 0
    say("SMOKE finished: " + ("tests ok" if ok else "TESTS FAILED OR TREE DIRTY (see logs/tests.log)"))
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["flip", "smoke"])
    ap.add_argument("--config", default="configs/flip.yaml")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = yaml.safe_load(Path(a.config).read_text())
    root = cfg["paths"]["results_root"] if a.mode == "flip" else "results_flip_smoke"
    exp = os.environ.get("FLIP_EXPORT") or ("/kaggle/working/kv_results" if Path("/kaggle/working").is_dir() else "")
    work = REPO / root / "_flip"
    mapping = {"_flip": work, "_w1": REPO / (root + "_w1")}
    if a.mode == "flip":
        for s in cfg["flip"]["screen"]:
            sub = setting_dir(cfg, s)
            mapping[sub] = REPO / root / sub
        resume_from_inputs(mapping)
    r = Runner(cfg, a.max_hours or float(cfg["flip"]["max_hours"]), work, Path(exp) if exp else None)
    if a.mode == "flip":
        r.export_items = [(dst, name) for name, dst in mapping.items()]
        r.export_items += [(REPO / root / f, f) for f in ("flip_decision.json", "flip_screen_report.txt")]
        r.export_items += [(REPO / root / f"flip_report_{sub}.txt", f"flip_report_{sub}.txt")
                           for sub in mapping if not sub.startswith("_")]
    else:
        r.export_items = [(REPO / root, "results_flip_smoke"), (REPO / (root + "_w1"), "results_flip_smoke_w1")]
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    r.n_gpu = max(1, sum(line.startswith("GPU ") for line in smi.splitlines()))
    gpus = f"{r.n_gpu} GPU(s): " + smi.replace("\n", " | ")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    say(f"mode={a.mode} commit={commit} | {gpus} | deadline in {r.left() / 3600:.2f} h | export -> {exp or '-'}")
    r.export_loop()
    try:
        rc = flip(r, cfg, Path(a.config), a.skip_tests) if a.mode == "flip" else smoke(r, cfg, a.skip_tests)
    except Exception as e:   # noqa: BLE001  (always export what exists)
        import traceback
        traceback.print_exc()
        say(f"ERROR: {type(e).__name__}: {str(e)[:200]}")
        rc = 1
    (work / "status.json").write_text(json.dumps(STATUS, indent=1))
    r.final_export()
    say("jobs: " + ", ".join(f"{s['job']}={s['status']}/{s['seconds']}s" for s in STATUS))
    say(f"finished with code {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
