"""ecfr-mcp: local stdio MCP server over the eCFR Markdown corpus.

Tier selection is environmental (see retrieval.resolve_tier):
  ECFR_MCP_TIER=free|best     pinned tier
  OPENROUTER_API_KEY set      best tier (LLM rerank)
  otherwise                   free tier (citation fast-path + vectors)

Data dir: ECFR_MCP_DATA, or data/ at the repository root.

Tools:
  search_corpus(query, top_k)      ranked sections (tier-appropriate)
  get_section(citation, as_of)     full section text, optionally historical
  version_history(citation)        every version with effective dates
  list_programs()                  programs with current section counts
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from . import retrieval

DATA_DIR = Path(os.environ.get("ECFR_MCP_DATA",
                               Path(__file__).parent.parent / "data"))

mcp = MCPServer("ecfr-mcp")
_corpus: retrieval.Corpus | None = None
_tier: str = "free"
_tier_reason: str = ""


def corpus() -> retrieval.Corpus:
    global _corpus
    if _corpus is None:
        _corpus = retrieval.Corpus(DATA_DIR)
    return _corpus


def _hit_dict(h: retrieval.Hit) -> dict:
    return {"rank": h.rank, "citation": h.citation, "title": h.title,
            "program": h.program, "path": h.path, "score": round(h.score, 4)}


@mcp.tool(description="Search the eCFR corpus. Exact citations like '7 CFR 273.9' "
                       "resolve by direct lookup; everything else is ranked retrieval. "
                       "Uses the LLM rerank tier when OPENROUTER_API_KEY is set.")
async def search_corpus(query: str, top_k: int = 5) -> str:
    top_k = max(1, min(int(top_k), 20))
    if _tier == "best":
        hits, degraded = retrieval.search_best(corpus(), query, top_k)
    else:
        hits, degraded = retrieval.search_free(corpus(), query, top_k), False
    return json.dumps({
        "tier": _tier if not degraded else "free (degraded from best)",
        "tier_reason": _tier_reason,
        "query": query,
        "results": [_hit_dict(h) for h in hits],
    }, indent=1)


@mcp.tool(description="Get the full text of one CFR section. "
                       "as_of='YYYY-MM-DD' returns the version in force on that date. "
                       "If the section has no current text but historical versions exist "
                       "(repealed / [Reserved] / renumbered), reports last-in-force dates "
                       "instead of a bare not-found.")
async def get_section(citation: str, as_of: str | None = None) -> str:
    return json.dumps(retrieval.get_section(DATA_DIR, citation, as_of), indent=1)


@mcp.tool(description="List every version of a CFR section with effective dates.")
async def version_history(citation: str) -> str:
    return json.dumps(retrieval.version_history(DATA_DIR, citation), indent=1)


@mcp.tool(description="List benefit programs in the corpus with section counts.")
async def list_programs() -> str:
    return json.dumps(retrieval.list_programs(DATA_DIR), indent=1)


# --- Round 8 experimental filesystem tools, only with ECFR_MCP_FS=1 --------
# Read-only tools over the browsable tree from build/export_fs_corpus.py
# (ECFR_MCP_FS_ROOT, default fs-corpus/ at the repo root). Production
# behaviour is unchanged when the flag is unset.
if os.environ.get("ECFR_MCP_FS") == "1":
    from . import fs_tools as _fst

    _FS_ROOT = Path(os.environ.get(
        "ECFR_MCP_FS_ROOT", Path(__file__).parent.parent / "fs-corpus"))
    _fs: _fst.FsCorpus | None = None

    def _get_fs() -> _fst.FsCorpus:
        global _fs
        if _fs is None:
            _fs = _fst.FsCorpus(_FS_ROOT)
        return _fs

    def _fs_call(fn) -> str:
        try:
            return json.dumps(fn(_get_fs()), indent=1)
        except _fst.FsError as e:
            return json.dumps({"error": str(e)}, indent=1)

    @mcp.tool(description="List a directory in the browsable eCFR corpus tree.")
    async def list_directory(path: str = ".") -> str:
        return _fs_call(lambda fs: fs.list_directory(path))

    @mcp.tool(description="Recursive tree of a directory in the eCFR corpus tree (depth-capped).")
    async def directory_tree(path: str = ".", max_depth: int = 3) -> str:
        return _fs_call(lambda fs: fs.directory_tree(path, max_depth))

    @mcp.tool(description="Find files in the eCFR corpus tree by glob pattern on the file name.")
    async def search_files(pattern: str, path: str = ".") -> str:
        return _fs_call(lambda fs: fs.search_files(pattern, path))

    @mcp.tool(description="Read lines of a corpus file by line range, head, or tail.")
    async def read_file_range(path: str, start_line: int | None = None,
                              end_line: int | None = None,
                              head: int | None = None, tail: int | None = None) -> str:
        return _fs_call(lambda fs: fs.read_file_range(path, start_line, end_line, head, tail))

    @mcp.tool(description="Regex search over the full text of all corpus sections. "
                          "Returns path:line matches with context.")
    async def grep_corpus(pattern: str, max_results: int = 50, context: int = 1) -> str:
        return _fs_call(lambda fs: fs.grep_corpus(pattern, max_results, context))

    @mcp.tool(description="Regex search for several patterns at once (OR, deduped).")
    async def multi_grep(patterns: list[str], max_results: int = 50, context: int = 1) -> str:
        return _fs_call(lambda fs: fs.multi_grep(patterns, max_results, context))


async def main() -> None:
    global _tier, _tier_reason
    _tier, _tier_reason = retrieval.resolve_tier()
    # fail fast on missing data, not on first tool call
    if not (DATA_DIR / "meta.sqlite").exists():
        sys.exit(f"[ecfr-mcp] no index data in {DATA_DIR}. Install from a clone of the repo "
                 "(pip install -e .) or point ECFR_MCP_DATA at its data/ directory.")
    corpus()
    print(f"[ecfr-mcp] tier={_tier} ({_tier_reason}) data={DATA_DIR}",
          file=sys.stderr, flush=True)
    await mcp.run_stdio_async()


def run() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    run()
