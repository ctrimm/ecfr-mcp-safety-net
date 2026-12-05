"""Filesystem retrieval tools over a browsable eCFR corpus tree (Round 8).

Experimental, read-only, and gated: server.py only registers these tools
when ECFR_MCP_FS=1. The tree is produced by build/export_fs_corpus.py:

    fs-corpus/
      INDEX.md
      title-7/INDEX.md
      title-7/part-273/INDEX.md
      title-7/part-273/7-cfr-273-9.md
      ...

Every path argument is resolved and confined to the corpus root; anything
escaping the root (.., symlinks, absolute paths outside it) is rejected.
"""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path

MAX_GREP_RESULTS = 200
MAX_TREE_ENTRIES = 500
MAX_READ_LINES = 400


class FsError(Exception):
    pass


def _parse_frontmatter(text: str) -> dict:
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---", 4)
    if end == -1:
        return {}
    out = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


class FsCorpus:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FsError(f"fs corpus root not found: {self.root}")
        self._index: dict[str, str] | None = None  # citation -> rel path

    # -- safety ---------------------------------------------------------
    def _resolve(self, rel: str) -> Path:
        p = (self.root / rel).resolve() if not Path(rel).is_absolute() else Path(rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise FsError(f"path escapes corpus root: {rel}")
        return p

    def _rel(self, p: Path) -> str:
        return str(p.relative_to(self.root))

    def section_files(self) -> list[Path]:
        return sorted(
            p for p in self.root.rglob("*.md")
            if p.name != "INDEX.md" and "--as-of-" not in p.name
        )

    def citation_index(self) -> dict[str, str]:
        if self._index is None:
            idx = {}
            for p in self.section_files():
                fm = _parse_frontmatter(p.read_text(encoding="utf-8", errors="replace")[:2000])
                cite = fm.get("citation")
                if cite:
                    idx[cite] = self._rel(p)
            self._index = idx
        return self._index

    def path_for_citation(self, citation: str) -> str | None:
        return self.citation_index().get(citation.strip())

    # -- browse / read --------------------------------------------------
    def list_directory(self, rel: str = ".") -> dict:
        p = self._resolve(rel)
        if not p.is_dir():
            raise FsError(f"not a directory: {rel}")
        entries = [
            {"name": c.name, "type": "dir" if c.is_dir() else "file",
             "path": self._rel(c)}
            for c in sorted(p.iterdir())
        ]
        return {"path": self._rel(p) if p != self.root else ".", "entries": entries}

    def directory_tree(self, rel: str = ".", max_depth: int = 3) -> dict:
        base = self._resolve(rel)
        if not base.is_dir():
            raise FsError(f"not a directory: {rel}")
        max_depth = max(1, min(int(max_depth), 6))
        count = [0]

        def walk(d: Path, depth: int):
            if count[0] >= MAX_TREE_ENTRIES:
                return {"name": d.name, "truncated": True}
            node = {"name": d.name, "type": "dir", "children": []}
            for c in sorted(d.iterdir()):
                count[0] += 1
                if count[0] >= MAX_TREE_ENTRIES:
                    node["children"].append({"name": "...", "truncated": True})
                    break
                if c.is_dir() and depth < max_depth:
                    node["children"].append(walk(c, depth + 1))
                else:
                    node["children"].append(
                        {"name": c.name, "type": "dir" if c.is_dir() else "file"})
            return node

        return {"path": self._rel(base) if base != self.root else ".",
                "tree": walk(base, 0)}

    def search_files(self, pattern: str, rel: str = ".") -> dict:
        base = self._resolve(rel)
        hits = []
        for p in sorted(base.rglob("*")):
            if p.is_file() and fnmatch.fnmatch(p.name, pattern):
                hits.append(self._rel(p))
                if len(hits) >= MAX_TREE_ENTRIES:
                    break
        return {"pattern": pattern, "matches": hits, "count": len(hits)}

    def read_file_range(self, rel: str, start_line: int | None = None,
                        end_line: int | None = None, head: int | None = None,
                        tail: int | None = None) -> dict:
        p = self._resolve(rel)
        if not p.is_file():
            raise FsError(f"not a file: {rel}")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if head is not None:
            sel = lines[:max(0, int(head))]
            start = 1
        elif tail is not None:
            n = max(0, int(tail))
            sel = lines[total - n:] if n else []
            start = total - len(sel) + 1
        else:
            s = max(1, int(start_line or 1))
            e = min(total, int(end_line) if end_line is not None else s + 99)
            sel = lines[s - 1:e]
            start = s
        if len(sel) > MAX_READ_LINES:
            sel = sel[:MAX_READ_LINES]
        return {"path": self._rel(p), "total_lines": total,
                "start_line": start,
                "lines": [f"{start + i}: {ln}" for i, ln in enumerate(sel)]}

    # -- content grep ---------------------------------------------------
    def _grep_one(self, rx: re.Pattern, context: int, cap: int) -> list[dict]:
        out = []
        ctx = max(0, min(int(context), 3))
        for p in self.section_files():
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            for i, ln in enumerate(lines):
                if rx.search(ln):
                    lo, hi = max(0, i - ctx), min(len(lines), i + ctx + 1)
                    out.append({"path": self._rel(p), "line": i + 1,
                                "match": ln.strip()[:300],
                                "context": [lines[j].strip()[:300] for j in range(lo, hi)]})
                    if len(out) >= cap:
                        return out
        return out

    def grep_corpus(self, pattern: str, max_results: int = 50,
                    context: int = 1, case_sensitive: bool = False) -> dict:
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            rx = re.compile(pattern, flags)
        except re.error as e:
            raise FsError(f"bad regex: {e}")
        cap = max(1, min(int(max_results), MAX_GREP_RESULTS))
        hits = self._grep_one(rx, context, cap)
        return {"pattern": pattern, "count": len(hits), "results": hits}

    def multi_grep(self, patterns: list[str], max_results: int = 50,
                   context: int = 1, case_sensitive: bool = False) -> dict:
        """OR semantics across patterns, deduped by (path, line)."""
        flags = 0 if case_sensitive else re.IGNORECASE
        cap = max(1, min(int(max_results), MAX_GREP_RESULTS))
        seen: dict[tuple, dict] = {}
        per_pattern = {}
        for pat in patterns:
            try:
                rx = re.compile(pat, flags)
            except re.error as e:
                raise FsError(f"bad regex {pat!r}: {e}")
            hits = self._grep_one(rx, context, cap)
            per_pattern[pat] = len(hits)
            for h in hits:
                key = (h["path"], h["line"])
                if key not in seen:
                    seen[key] = h
                    if len(seen) >= cap:
                        break
            if len(seen) >= cap:
                break
        results = sorted(seen.values(), key=lambda h: (h["path"], h["line"]))
        return {"patterns": list(patterns), "per_pattern_counts": per_pattern,
                "count": len(results), "results": results}
