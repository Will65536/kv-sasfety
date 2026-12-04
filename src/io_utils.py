"""JSONL I/O with resume-by-key, run metadata, and model loading shared by the pipeline stages."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Iterator


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    # split("\n"), not splitlines(): records are written with ensure_ascii=False, so a generation may contain
    # U+2028 / U+2029 / U+0085, which splitlines() treats as line breaks (the record would be dropped as partial).
    for line in p.read_text().split("\n"):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            # A crash mid-write leaves at most one partial last line; skip it (the item is redone).
            continue
    return out


def append_jsonl(path: str | Path, rec: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lead = ""
    if p.exists() and p.stat().st_size:
        with p.open("rb") as f:
            f.seek(-1, 2)
            lead = "" if f.read(1) == b"\n" else "\n"  # isolate a partial line left by a crash
    with p.open("a") as f:
        f.write(lead + json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def run_key(rec: dict) -> str:
    """Stage-4/5 key: case, length, condition, token budget ("-" for full)."""
    b = rec.get("budget")
    return f"{rec['case_id']}|{rec['length']}|{rec['condition']}|{'-' if b is None else b}"


def done_keys(path: str | Path, key_fn=run_key) -> set[str]:
    return {key_fn(r) for r in read_jsonl(path)}


def latest_by_key(records: Iterable[dict], key_fn=run_key) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in records:
        out[key_fn(r)] = r
    return out


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"]) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def config_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def versions() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    import torch
    import transformers

    def pkg(name: str) -> str:
        try:
            return version(name)
        except PackageNotFoundError:
            return "unknown"

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "kvpress": pkg("kvpress"), "fire": pkg("fire"),
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


class RunMeta:
    """Writes results/<model>/run_meta.json; one entry per pipeline invocation (appended to a list)."""

    def __init__(self, out_dir: Path, model: str, cfg_path: str, extra: dict):
        self.path = out_dir / "run_meta.json"
        self.entry = {"model": model, "git_commit": git_commit(), "config": cfg_path,
                      "config_hash": config_hash(cfg_path), "versions": versions(),
                      "start": time.strftime("%Y-%m-%dT%H:%M:%S"), "end": None, **extra}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.entry["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.entry["status"] = "ok" if exc_type is None else f"error: {exc_type.__name__}"
        old = json.loads(self.path.read_text()) if self.path.exists() else []
        old = old if isinstance(old, list) else [old]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(old + [self.entry], indent=2))
        return False


def load_model(name: str, dtype: str = "bfloat16", seed: int = 0, revision: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if os.environ.get("MULTI_GPU") == "1":   # e.g. Qwen3-32B on 2x A40 (single-turn screens only; needs accelerate)
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=getattr(torch, dtype),
                                                     device_map="auto").eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=getattr(torch, dtype)).to("cuda").eval()
    return model, tok


def model_tag(name: str) -> str:
    return name.split("/")[-1].lower()


def chunks(xs: list, n: int) -> Iterator[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]
