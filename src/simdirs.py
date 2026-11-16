"""SimShell with directory support (subclass; src/simtool.py is unchanged).

SimShell's overlay holds files only, so `mkdir d` left no trace (a later `ls` did not show d) and `cp/mv f d/`
wrote a file at the directory path. This subclass adds:
- mkdir [-p] <dirs>: records an invisible marker file <dir>/.simdir in the overlay, so ls/find see the directory.
- cp/mv <src> <dir>: if the target is a known directory (marker, seeded subfolder, or trailing "/"), the file goes
  to <dir>/<basename(src)>. mv also removes an overlay source (seed files are read-only and stay).
- Listings hide the marker. Everything else is delegated to SimShell.
"""
from __future__ import annotations

import posixpath
import shlex

from src.simtool import EXIT_OK, SimShell

MARKER = ".simdir"


class SimShellDirs(SimShell):
    def _is_dir(self, path: str) -> bool:
        root = self._norm(path).rstrip("/") + "/"
        return any(k.startswith(root) for k in list(self.overlay) + list(self._seed_files()))

    def _list(self, path):
        out = super()._list(path)
        return "\n".join(n for n in out.split("\n") if n and n != MARKER) if out else out

    def _run_simple(self, cmd: str) -> str:
        try:
            toks = shlex.split(cmd)
        except ValueError:
            return super()._run_simple(cmd)
        if not toks:
            return super()._run_simple(cmd)
        prog = posixpath.basename(toks[0])
        args = [t for t in toks[1:] if not t.startswith("-")]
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
