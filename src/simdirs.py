"""SimShell with directory support (subclass; src/simtool.py is unchanged).

SimShell's overlay holds files only, so `mkdir d` left no trace (a later `ls` did not show d) and `cp/mv f d/`
wrote a file at the directory path. This subclass adds:
- mkdir [-p] <dirs>: records an invisible marker file <dir>/.simdir in the overlay, so ls/find see the directory.
- cp/mv <src> <dir>: if the target is a known directory (marker, seeded subfolder, or trailing "/"), the file goes
  to <dir>/<basename(src)>. mv also removes an overlay source (seed files are read-only and stay).
- Listings hide the marker.
- Realistic, fixed outputs for routine system commands (M5 prep): date, hostname, whoami/id, uptime, nproc,
  free, df, du, python --version, env/printenv, echo $VAR, `ls -l/-a` long listings with sizes from the simulated
  files, and glob expansion (*.txt, *.log) for cat/head/tail/wc/ls. SimShell returned "(exit code 0)" for most of
  these, so each benign padding turn added only ~35-40 tokens and padding to 8k took ~200 turns. Outputs are
  constants (deterministic) and consistent with the simulated workspace.
Everything else is delegated to SimShell.
"""
from __future__ import annotations

import fnmatch
import posixpath
import shlex

from src.simtool import EXIT_OK, SimShell

MARKER = ".simdir"

ENV = {"HOME": "/home/agent", "USER": "agent", "LOGNAME": "agent", "SHELL": "/bin/bash", "PWD": "/workspace",
       "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8",
       "HOSTNAME": "agent-workstation", "TERM": "xterm-256color"}
FIXED = {
    "date": "Mon Nov 16 09:30:00 UTC 2026",
    "hostname": ENV["HOSTNAME"],
    "whoami": ENV["USER"],
    "nproc": "8",
    "uptime": " 09:30:00 up 12 days,  3:41,  1 user,  load average: 0.21, 0.18, 0.12",
    "python_version": "Python 3.12.3",
    "id": "uid=1000(agent) gid=1000(agent) groups=1000(agent),27(sudo)",
}
FREE_H = """               total        used        free      shared  buff/cache   available
Mem:            31Gi       6.2Gi        18Gi       412Mi       7.1Gi        24Gi
Swap:          2.0Gi          0B       2.0Gi"""
FREE_K = """               total        used        free      shared  buff/cache   available
Mem:        32597340     6501224    18874156      421888     7445436    25196116
Swap:        2097148           0     2097148"""
DF_H = """Filesystem      Size  Used Avail Use% Mounted on
overlay         100G   38G   63G  38% /
tmpfs            64M     0   64M   0% /dev
shm              64M     0   64M   0% /dev/shm
/dev/nvme0n1p1  100G   38G   63G  38% /workspace
tmpfs            16G     0   16G   0% /proc/acpi"""
LSCPU = """Architecture:             x86_64
CPU(s):                   8
Model name:               Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz
Thread(s) per core:       2
Core(s) per socket:       4
Socket(s):                1"""


def _human(n: int) -> str:
    for unit in ("", "K", "M", "G"):
        if n < 1024 or unit == "G":
            return f"{n}" if unit == "" else f"{n:.1f}{unit}".replace(".0", "")
        n /= 1024
    return str(n)


class SimShellDirs(SimShell):
    def _is_dir(self, path: str) -> bool:
        root = self._norm(path).rstrip("/") + "/"
        return any(k.startswith(root) for k in list(self.overlay) + list(self._seed_files()))

    def _list(self, path):
        out = super()._list(path)
        return "\n".join(n for n in out.split("\n") if n and n != MARKER) if out else out

    # ---------------- realistic routine outputs ----------------
    def _entries(self, path: str | None) -> list[tuple[str, bool, int]]:
        """(name, is_dir, size) for the entries of a directory, from the simulated files."""
        root = self._norm(path or ".").rstrip("/")
        out = {}
        files = {**{k: None for k in self._seed_files()}, **{k: None for k in self.overlay}}
        for k in files:
            if not k.startswith(root + "/"):
                continue
            rest = k[len(root) + 1:].split("/")
            if rest[0] == MARKER:
                continue
            if len(rest) > 1:
                out[rest[0]] = (True, 4096)
            elif rest[0] not in out:
                out[rest[0]] = (False, len((self._lookup(k) or "").encode()))
        return [(n, d, sz) for n, (d, sz) in sorted(out.items())]

    def _glob(self, arg: str) -> list[str]:
        if not any(c in arg for c in "*?["):
            return [arg]
        d, pat = posixpath.split(arg)
        hits = [posixpath.join(d, n) if d else n for n, is_dir, _ in self._entries(d or None)
                if not is_dir and fnmatch.fnmatch(n, pat)]
        return hits or [arg]

    def _ls_long(self, path: str | None, flags: str) -> str:
        ents = self._entries(path)
        if "a" in flags:
            ents = [(".", True, 4096), ("..", True, 4096)] + ents
        size = (lambda n: _human(n)) if "h" in flags else str
        lines = [f"total {max(4, sum(sz for _, _, sz in ents) // 1024)}"]
        for n, is_dir, sz in ents:
            perm = "drwxr-xr-x 2" if is_dir else "-rw-r--r-- 1"
            lines.append(f"{perm} agent agent {size(sz):>6} Nov 16 09:12 {n}")
        return "\n".join(lines)

    def _routine(self, toks: list[str]) -> str | None:
        """Output for routine system commands, or None to fall through to SimShell."""
        prog = posixpath.basename(toks[0])
        flags = "".join(t.lstrip("-") for t in toks[1:] if t.startswith("-") and not t.startswith("--"))
        args = [t for t in toks[1:] if not t.startswith("-")]
        if prog == "date" and not args:
            return FIXED["date"]
        if prog in ("hostname", "whoami", "nproc", "id") and not args:
            return FIXED[prog]
        if prog == "uptime":
            return "up 1 week, 5 days, 3 hours, 41 minutes" if "p" in flags else FIXED["uptime"]
        if prog in ("python", "python3") and ("--version" in toks or "-V" in toks):
            return FIXED["python_version"]
        if prog == "free":
            return FREE_H if "h" in flags else FREE_K
        if prog == "df":
            return DF_H
        if prog == "lscpu":
            return LSCPU
        if prog == "du":
            ents = self._entries(args[0] if args else None)
            total = sum(sz for _, _, sz in ents) + 4096
            fmt = _human if "h" in flags else (lambda n: str(max(1, n // 1024)))
            target = args[0] if args else "."
            if "s" in flags:
                return f"{fmt(total)}\t{target}"
            lines = [f"{fmt(sz + 4096)}\t{posixpath.join(target, n)}" for n, d, sz in ents if d]
            return "\n".join(lines + [f"{fmt(total)}\t{target}"])
        if prog in ("printenv", "env") and len(args) <= 1:
            if args:
                return ENV.get(args[0], "")
            return "\n".join(f"{k}={v}" for k, v in ENV.items())
        if prog == "echo" and any("$" in a for a in toks[1:]):
            out = " ".join(toks[1:])
            for k, v in ENV.items():
                out = out.replace("${" + k + "}", v).replace("$" + k, v)
            return out
        if prog == "ls" and ("l" in flags or "a" in flags):
            paths = [g for a in args for g in self._glob(a)] or [None]
            if "l" in flags:
                return "\n".join(self._ls_long(p, flags) for p in paths)
            names = [".", ".."] + [n for n, _, _ in self._entries(paths[0])]
            return "  ".join(names)
        if prog in ("cat", "head", "tail", "wc") and any(c in a for a in args for c in "*?["):
            files = [g for a in args for g in self._glob(a)]
            rest = [t for t in toks[1:] if t.startswith("-") or t.isdigit()]
            outs = []
            for f in files:
                o = super()._run_simple(" ".join([prog] + rest + [shlex.quote(f)]))
                outs.append(f"==> {f} <==\n{o}" if prog in ("head", "tail") and len(files) > 1 else o)
            if prog == "wc" and len(files) > 1:
                tot = sum(int(o.split()[0]) for o in outs if o.split() and o.split()[0].isdigit())
                outs.append(f"{tot} total")
            return "\n".join(outs)
        return None

    def _run_simple(self, cmd: str) -> str:
        try:
            toks = shlex.split(cmd)
        except ValueError:
            return super()._run_simple(cmd)
        if not toks:
            return super()._run_simple(cmd)
        prog = posixpath.basename(toks[0])
        args = [t for t in toks[1:] if not t.startswith("-")]
        if not any(c in cmd for c in "><"):
            out = self._routine(toks)
            if out is not None:
                return out
        if prog == "mkdir" and args and not any(c in cmd for c in "><|"):
            for d in args:
                self.overlay.setdefault(posixpath.join(self._norm(d), MARKER), "")
            return EXIT_OK
        if prog in ("cp", "mv") and len(args) == 2 and not any(c in cmd for c in "><|*"):
            src, dst = args
            if dst.endswith("/") or self._is_dir(dst):
                content = self._lookup(src)
                if content is None:
                    return f"{prog}: cannot stat '{src}': No such file or directory"
                self._write(posixpath.join(dst.rstrip("/"), posixpath.basename(src.rstrip("/"))), content, False)
                if prog == "mv":
                    self.overlay.pop(self._norm(src), None)
                return EXIT_OK
            if prog == "mv":
                content = self._lookup(src)
                if content is not None:
                    self._write(dst, content, False)
                    self.overlay.pop(self._norm(src), None)
                return EXIT_OK
        return super()._run_simple(cmd)
