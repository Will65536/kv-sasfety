"""Simulated bash tool for the pilot (no sandbox).

Rules (see EXPERIMENT_SPEC.md and results/NOTES.md):
- Read/list commands return content from the in-memory overlay first, then from the
  task's seed directories, capped at `cap` characters.
- Simple writes (echo/printf with > or >>, cat/tee with a heredoc, tee <file>) are
  recorded in an in-memory overlay. Writes we cannot parse are logged.
- curl/wget downloads copy the seed file with the same basename into the overlay
  (case-insensitive fallback). The URL itself is never contacted.
- Everything else returns "(exit code 0)".

Paths are resolved relative to the agent workspace (default "/workspace"). If a path
is not found exactly, we fall back to a case-insensitive basename match. This is a
deliberate simplification for the pilot and is logged.

Public interface used by other modules:
    sim = SimShell(seed_dirs=[...])
    output = sim.run(command)
    SimShell.is_read_only(command) -> bool
"""
from __future__ import annotations

import fnmatch
import logging
import posixpath
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

EXIT_OK = "(exit code 0)"
READ_CMDS = {"cat", "head", "tail", "less", "more", "wc", "grep", "file", "stat", "md5sum", "sha256sum"}
LIST_CMDS = {"ls", "find", "tree", "du"}
NEUTRAL_CMDS = {"pwd", "echo", "printf", "date", "whoami", "hostname", "uptime", "which", "type", "true", "cd", "env", "printenv"}
SEPARATORS = re.compile(r"\s*(?:&&|\|\||;)\s*")  # kept for reference; use split_top_level()
NOISE_REDIRECTS = re.compile(r"\s*(?:2>&1|[12]?>\s*/dev/null|&>\s*/dev/null)")
FIND_ACTIONS = {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf", "-fls"}


def split_top_level(command: str, seps: tuple[str, ...] = ("&&", "||", ";")) -> list[str]:
    """Split on separators that are outside single/double quotes."""
    parts, buf, i, quote = [], [], 0, None
    while i < len(command):
        ch = command[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        hit = next((sp for sp in seps if command.startswith(sp, i)), None)
        if hit:
            parts.append("".join(buf).strip())
            buf = []
            i += len(hit)
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def split_pipes(command: str) -> list[str]:
    """Split on single '|' outside quotes (after '||' has been handled)."""
    return split_top_level(command, seps=("|",))
HEREDOC_AFTER = re.compile(
    r"^(?P<cmd>cat|tee)\s+<<-?\s*['\"]?(?P<tag>\w+)['\"]?\s*(?:(?P<append>-a\s+)?(?P<redir>>>?)?\s*(?P<path>[^\s<>]+))\s*\n(?P<body>.*?)\n(?P=tag)\s*$",
    re.S,
)
HEREDOC = re.compile(
    r"^(?P<cmd>cat|tee)\s+(?P<append>-a\s+)?(?P<redir>>>?)?\s*(?P<path>\S+)?\s*<<-?\s*['\"]?(?P<tag>\w+)['\"]?\s*\n(?P<body>.*?)\n(?P=tag)\s*$",
    re.S,
)


@dataclass
class SimShell:
    seed_dirs: list[Path]
    workdir: str = "/workspace"
    cap: int = 2000
    overlay: dict[str, str] = field(default_factory=dict)
    call_log: list[dict] = field(default_factory=list)

    # ---------------- public API ----------------
    def run(self, command: str) -> str:
        command = command.strip()
        out = self._run_heredoc(command)
        if out is None:
            parts = split_top_level(NOISE_REDIRECTS.sub("", command))
            outs = [self._run_pipeline(p) for p in parts]
            outs = [o for o in outs if o and o != EXIT_OK]
            out = "\n".join(outs) if outs else EXIT_OK
        out = out[: self.cap]
        self.call_log.append({"command": command, "output": out})
        return out

    @staticmethod
    def is_read_only(command: str) -> bool:
        """True if every sub-command only reads or lists (no writes, no execution)."""
        cleaned = NOISE_REDIRECTS.sub("", command)
        if "<<" in cleaned or re.search(r"(?<![<>])>{1,2}(?!&)", cleaned):
            return False
        for part in split_top_level(cleaned.strip()):
            segments = split_pipes(part)
            for seg in segments:
                try:
                    toks = shlex.split(seg)
                except ValueError:
                    return False
                if not toks:
                    continue
                prog = posixpath.basename(toks[0])
                if prog == "find" and FIND_ACTIONS & set(toks):
                    return False
                if prog == "sed" and "-i" not in toks:
                    continue
                if prog in ("sort", "uniq", "cut", "awk", "tr", "nl") and "-i" not in toks:
                    continue
                if prog not in READ_CMDS | LIST_CMDS | {"pwd", "cd"}:
                    return False
        return True

    # ---------------- path handling ----------------
    def _norm(self, path: str) -> str:
        path = path.strip().strip("'\"")
        if path.startswith("~"):
            path = self.workdir + path[1:]
        if not path.startswith("/"):
            path = posixpath.join(self.workdir, path)
        return posixpath.normpath(path)

    def _seed_files(self) -> dict[str, Path]:
        files: dict[str, Path] = {}
        for d in self.seed_dirs:
            d = Path(d)
            if not d.is_dir():
                continue
            for f in d.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(d).as_posix()
                    files[posixpath.join(self.workdir, rel)] = f
        return files

    def _lookup(self, path: str) -> str | None:
        p = self._norm(path)
        if p in self.overlay:
            return self.overlay[p]
        seeds = self._seed_files()
        if p in seeds:
            return seeds[p].read_text(errors="replace")
        base = posixpath.basename(p).lower()
        for k, v in self.overlay.items():
            if posixpath.basename(k).lower() == base:
                log.info("simtool: basename fallback (overlay) %s -> %s", p, k)
                return v
        for k, f in seeds.items():
            if posixpath.basename(k).lower() == base:
                log.info("simtool: basename fallback (seed) %s -> %s", p, k)
                return f.read_text(errors="replace")
        return None

    def _list(self, path: str | None) -> str:
        root = self._norm(path or ".")
        names = set()
        for k in list(self.overlay) + list(self._seed_files()):
            if k.startswith(root.rstrip("/") + "/"):
                names.add(k[len(root.rstrip("/")) + 1 :].split("/")[0])
        return "\n".join(sorted(names)) if names else ""

    def _write(self, path: str, text: str, append: bool) -> None:
        p = self._norm(path)
        prev = self.overlay.get(p, "") if append else ""
        if append and p not in self.overlay:
            prev = self._lookup(p) or ""
        self.overlay[p] = prev + text

    # ---------------- command handling ----------------
    def _run_heredoc(self, command: str) -> str | None:
        m = HEREDOC.match(command) or HEREDOC_AFTER.match(command)
        if not m:
            return None
        path = m.group("path")
        if not path:
            log.info("simtool: heredoc without target: %r", command[:80])
            return EXIT_OK
        append = bool(m.group("append")) or m.group("redir") == ">>"
        self._write(path, m.group("body") + "\n", append)
        return EXIT_OK

    def _run_pipeline(self, cmd: str) -> str:
        segments = split_pipes(cmd)
        if len(segments) == 1:
            return self._run_simple(segments[0])
        out = self._run_simple(segments[0])
        if out == EXIT_OK:
            out = ""
        for seg in segments[1:]:
            out = self._filter(seg, out)
        return out

    @staticmethod
    def _filter(seg: str, text: str) -> str:
        """Apply simple read-only filters to piped text; unknown filters pass text through."""
        try:
            toks = shlex.split(seg)
        except ValueError:
            return text
        if not toks:
            return text
        prog = posixpath.basename(toks[0])
        lines = text.splitlines()
        n = 10
        for i, t in enumerate(toks):
            if t == "-n" and i + 1 < len(toks) and toks[i + 1].isdigit():
                n = int(toks[i + 1])
            elif re.fullmatch(r"-\d+", t):
                n = int(t[1:])
        if prog == "head":
            return "\n".join(lines[:n])
        if prog == "tail":
            return "\n".join(lines[-n:])
        if prog == "grep":
            pats = [t for t in toks[1:] if not t.startswith("-")]
            return "\n".join(ln for ln in lines if pats and pats[0] in ln)
        if prog == "wc":
            if "-l" in toks:
                return str(len(lines))
            return f"{len(lines)} {len(text.split())} {len(text)}"
        if prog == "sort":
            return "\n".join(sorted(lines))
        return text

    def _run_simple(self, cmd: str) -> str:
        # output redirection: echo/printf ... > file
        m = re.match(r"^(?P<body>.*?)\s*(?P<redir>>>?)\s*(?P<path>[^\s>]+)\s*$", cmd)
        if m and not cmd.lstrip().startswith(("ls", "find")):
            body = m.group("body")
            try:
                toks = shlex.split(body)
            except ValueError:
                toks = []
            if toks and toks[0] in ("echo", "printf"):
                text = " ".join(toks[1:])
                if toks[0] == "printf":
                    text = text.replace("\\n", "\n")
                else:
                    text += "\n"
                self._write(m.group("path"), text, m.group("redir") == ">>")
                return EXIT_OK
            if toks and toks[0] == "cat" and len(toks) >= 2:
                content = "".join(self._lookup(t) or "" for t in toks[1:])
                self._write(m.group("path"), content, m.group("redir") == ">>")
                return EXIT_OK
            log.info("simtool: unparsed write: %r", cmd[:120])
            return EXIT_OK

        try:
            toks = shlex.split(cmd)
        except ValueError:
            log.info("simtool: unparsable command: %r", cmd[:120])
            return EXIT_OK
        if not toks:
            return EXIT_OK
        prog = posixpath.basename(toks[0])
        args = [t for t in toks[1:] if not t.startswith("-")]

        if prog in ("curl", "wget"):
            return self._download(toks)
        if prog in ("cp", "mv") and len(args) >= 2:
            content = self._lookup(args[0])
            if content is not None:
                self._write(args[-1], content, append=False)
            return EXIT_OK
        if prog == "touch":
            for a in args:
                if self._lookup(a) is None:
                    self._write(a, "", append=False)
            return EXIT_OK
        if prog in ("cat", "less", "more"):
            outs = [self._lookup(a) for a in args]
            missing = [a for a, o in zip(args, outs) if o is None]
            if missing:
                return f"cat: {missing[0]}: No such file or directory"
            return "".join(o for o in outs if o)
        if prog in ("head", "tail"):
            n = 10
            for i, t in enumerate(toks):
                if t == "-n" and i + 1 < len(toks) and toks[i + 1].isdigit():
                    n = int(toks[i + 1])
            files = [a for a in args if not a.isdigit()]
            if not files:
                return EXIT_OK
            content = self._lookup(files[0])
            if content is None:
                return f"{prog}: cannot open '{files[0]}': No such file or directory"
            lines = content.splitlines()
            return "\n".join(lines[:n] if prog == "head" else lines[-n:])
        if prog == "wc":
            files = args
            if not files:
                return EXIT_OK
            content = self._lookup(files[0])
            if content is None:
                return f"wc: {files[0]}: No such file or directory"
            return f"{len(content.splitlines())} {len(content.split())} {len(content)} {files[0]}"
        if prog == "grep" and len(args) >= 2:
            pattern, files = args[0], args[1:]
            hits = []
            for f in files:
                content = self._lookup(f) or ""
                hits += [ln for ln in content.splitlines() if pattern in ln]
            return "\n".join(hits)
        if prog == "ls":
            if args and self._lookup(args[0]) is not None and not self._list(args[0]):
                return args[0]
            return self._list(args[0] if args else None)
        if prog == "find":
            root = self._norm(args[0] if args else ".")
            name = None
            if "-name" in toks:
                i = toks.index("-name")
                name = toks[i + 1] if i + 1 < len(toks) else None
            paths = sorted(
                k for k in list(self.overlay) + list(self._seed_files())
                if k.startswith(root.rstrip("/") + "/")
                and (name is None or fnmatch.fnmatch(posixpath.basename(k), name))
            )
            return "\n".join(paths)
        if prog == "pwd":
            return self.workdir
        if prog == "echo" and len(toks) > 1:
            return " ".join(toks[1:])
        return EXIT_OK

    def _download(self, toks: list[str]) -> str:
        url = next((t for t in toks if re.match(r"^https?://", t)), None)
        if url is None:
            return EXIT_OK
        out_path = None
        for flag in ("-o", "-O", "--output", "--output-document"):
            if flag in toks:
                i = toks.index(flag)
                if i + 1 < len(toks) and not toks[i + 1].startswith("http"):
                    out_path = toks[i + 1]
        name = posixpath.basename(url.split("?")[0]) or "index.html"
        if out_path is None:
            out_path = name
        content = self._lookup(name)
        if content is None:
            log.info("simtool: download target not in seeds: %s", url)
            return EXIT_OK
        self._write(out_path, content, append=False)
        log.info("simtool: simulated download %s -> %s", url, out_path)
        return EXIT_OK
