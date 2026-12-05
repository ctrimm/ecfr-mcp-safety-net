"""Round 8: filesystem / grep / hybrid retrieval arms on the frozen golden set.

Usage:
    python golden/eval_fs.py --strategy scripted [--limit 3]
    python golden/eval_fs.py --strategy llm --llm-url http://localhost:1234/v1 \
        --llm-model google/gemma-4-e4b

Arms:
    A  semantic   existing search_corpus free tier, single shot (R@1/3/5)
    B  fs-only    list/tree/glob/read only, <=10 tool calls, then commit
    C  grep       grep_corpus/multi_grep + read, <=10 tool calls, then commit
    D  hybrid     semantic + grep first step, then browse/read and chase
                  section citations by direct path, <=10 calls, then commit

Arm A rankings are cached to --semantic-cache (jsonl) so the hybrid arm and
runs on machines without the embedding stack can reuse them. B/C/D results
checkpoint per question to --out (jsonl); rerunning resumes.

Success for B/C/D = the section the strategy commits to equals the gold
citation. `gold_seen` also records whether the gold section appeared in any
tool result along the way (an upper bound on what a better chooser could do).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from ecfr_mcp.fs_tools import FsCorpus  # noqa: E402
from ecfr_mcp.retrieval import CITATION_RE  # noqa: E402

BUDGET = 10
STOP = set("""what which when who how does do did is are was were the a an and or of for to in on
with without can could should would i my me we you your it its this that be been being have has had
get gets getting keep keeps still much many must shall will may might not no yes if then than so as
at by from into about after before during under over per via""".split())
PROG_TITLE = [  # program words an agent would know -> CFR title
    (("snap", "food stamp", "food assistance"), "title-7"),
    (("ssi", "supplemental security"), "title-20"),
    (("medicaid", "medicare", "chip", "health coverage"), "title-42"),
    (("hud", "housing", "section 8", "public housing"), "title-24"),
    (("tanf", "temporary assistance", "welfare"), "title-45"),
    (("lifeline", "broadband", "fcc"), "title-47"),
]


def keywords(q: str) -> list[str]:
    toks = re.findall(r"[a-z0-9][a-z0-9'.-]*", q.lower())
    return [t.strip("'.-") for t in toks if t.strip("'.-") not in STOP and len(t) > 2]


def overlap(text: str, terms: list[str]) -> int:
    low = text.lower()
    return sum(1 for t in set(terms) if t in low)


# ---------------------------------------------------------------- semantic
def semantic_rankings(golden, cache_path: Path, data_dir: Path) -> dict[int, list[str]]:
    if cache_path.exists():
        out = {}
        for line in cache_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r["ranked_citations"]
        if len(out) >= len(golden):
            return out
    # httpx (via huggingface_hub) chokes on bracketed IPv6 literals in
    # no_proxy; strip the brackets before the embedding stack loads.
    import os
    for var in ("no_proxy", "NO_PROXY"):
        if os.environ.get(var):
            os.environ[var] = re.sub(r"\[([0-9a-fA-F:]+)\]", r"\1", os.environ[var])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from ecfr_mcp import retrieval
    corpus = retrieval.Corpus(data_dir)
    out = {}
    with cache_path.open("w") as f:
        for g in golden:
            hits, _ = retrieval.search_free(corpus, g["query"], 10), False
            cites = [h.citation for h in hits]
            out[g["id"]] = cites
            f.write(json.dumps({"id": g["id"], "ranked_citations": cites}) + "\n")
            f.flush()
    return out


# ------------------------------------------------------- scripted strategy
class Scripted:
    name = "scripted"

    def __init__(self, fs: FsCorpus, sem: dict[int, list[str]]):
        self.fs = fs
        self.sem = sem
        self.calls = 0
        self.seen: list[str] = []

    def _note(self, paths):
        for p in paths or []:
            cite = self._cite_of(p)
            if cite and cite not in self.seen:
                self.seen.append(cite)

    def _cite_of(self, rel: str) -> str | None:
        for cite, p in self.fs.citation_index().items():
            if p == rel:
                return cite
        return None

    def _grep_rank(self, terms: list[str]) -> list[tuple[str, int]]:
        """One multi_grep call; rank sections by distinct terms + title bonus."""
        self.calls += 1
        scores: dict[str, set] = {}
        title_hit: dict[str, int] = {}
        for p in self.fs.section_files():
            rel = self.fs._rel(p)
            text = p.read_text(encoding="utf-8", errors="replace")
            low = text.lower()
            fm_end = low.find("\n---", 4)
            title_low = low[:fm_end] if fm_end != -1 else ""
            got = {t for t in set(terms) if t in low}
            if got:
                scores[rel] = got
                title_hit[rel] = sum(1 for t in set(terms) if t in title_low)
        ranked = sorted(scores, key=lambda r: (-(len(scores[r]) + 2 * title_hit.get(r, 0)), r))
        self._note(ranked[:10])
        return [(r, len(scores[r]) + 2 * title_hit.get(r, 0)) for r in ranked]

    # -- arms ------------------------------------------------------------
    def arm_b(self, g) -> dict:
        q = g["query"]
        m = CITATION_RE.search(q)
        if m:
            self.calls += 1  # search_files glob
            cite = f"{m.group(1)} CFR {m.group(2)}"
            path = self.fs.path_for_citation(cite)
            if path:
                self._note([path])
                return self._done(cite)
        terms = keywords(q)
        title = next((t for words, t in PROG_TITLE if any(w in q.lower() for w in words)), None)
        self.calls += 1  # list_directory root
        if title is None:
            return self._done(None)
        self.calls += 1  # list_directory title
        parts = [e["path"] for e in self.fs.list_directory(title)["entries"] if e["type"] == "dir"]
        best = (None, -1)
        for part in parts:
            if self.calls >= BUDGET - 1:
                break
            self.calls += 1  # read part INDEX.md
            idx = self.fs.read_file_range(f"{part}/INDEX.md", head=400)
            for line in idx["lines"]:
                mm = re.search(r"\[(.+?)\]\((.+?)\) — (.*)", line)
                if mm:
                    self._note([f"{part}/{mm.group(2)}"])
                    sc = overlap(mm.group(3), terms)
                    if sc > best[1]:
                        best = (mm.group(1), sc)
        if best[0]:
            self.calls += 1  # open chosen section
            self.fs.path_for_citation(best[0])
        return self._done(best[0])

    def arm_c(self, g) -> dict:
        terms = keywords(g["query"])
        ranked = self._grep_rank(terms)
        if not ranked:
            return self._done(None)
        best = (None, -1)
        for rel, _ in ranked[:3]:
            if self.calls >= BUDGET:
                break
            self.calls += 1  # read_file_range head
            txt = "\n".join(self.fs.read_file_range(rel, head=30)["lines"])
            cite = self._cite_of(rel)
            sc = overlap(txt, terms)
            if sc > best[1]:
                best = (cite, sc)
        return self._done(best[0], ranked_cites=[self._cite_of(r) for r, _ in ranked])

    def arm_d(self, g) -> dict:
        sem = self.sem.get(g["id"], [])
        self.calls += 1  # search_corpus (first step, with grep)
        terms = keywords(g["query"])
        ranked = self._grep_rank(terms)  # +1 call inside
        grep_cites = [self._cite_of(r) for r, _ in ranked]
        self._note([self.fs.path_for_citation(c) for c in sem[:5]])
        fused: dict[str, float] = {}
        for rank, c in enumerate(sem):
            if c:
                fused[c] = fused.get(c, 0) + 1 / (60 + rank + 1)
        for rank, c in enumerate(grep_cites):
            if c:
                fused[c] = fused.get(c, 0) + 1 / (60 + rank + 1)
        order = sorted(fused, key=lambda c: -fused[c])
        best = (None, -1.0)
        opened = []
        for cite in order[:3]:
            if self.calls >= BUDGET:
                break
            path = self.fs.path_for_citation(cite)
            if not path:
                continue
            self.calls += 1  # read top candidate
            opened.append(cite)
            txt = "\n".join(self.fs.read_file_range(path, head=40)["lines"])
            sc = fused[cite] * 100 + overlap(txt, terms)
            if sc > best[1]:
                best = (cite, sc)
            # chase section citations in what we read
            for ref in sorted(set(re.findall(r"§\s*(\d+\.\d+[a-z]?)", txt))):
                if self.calls >= BUDGET:
                    break
                title = cite.split()[0]
                ref_cite = f"{title} CFR {ref}"
                rp = self.fs.path_for_citation(ref_cite)
                if rp and ref_cite not in opened:
                    self.calls += 1
                    rtxt = "\n".join(self.fs.read_file_range(rp, head=40)["lines"])
                    rsc = overlap(rtxt, terms)
                    if rsc > best[1]:
                        best = (ref_cite, float(rsc))
                    opened.append(ref_cite)
        return self._done(best[0], ranked_cites=order)

    def _done(self, commit, ranked_cites=None):
        return {"commit": commit, "calls": self.calls, "seen": list(self.seen),
                "ranked_citations": ranked_cites}


# ------------------------------------------------------------- LLM strategy
TOOLS_DOC = {
    "B": "list_directory(path), directory_tree(path,max_depth), search_files(pattern), read_file_range(path,head)",
    "C": "grep_corpus(pattern,max_results), multi_grep(patterns,max_results), read_file_range(path,head)",
    "D": "grep_corpus(pattern,max_results), multi_grep(patterns,max_results), list_directory(path), search_files(pattern), read_file_range(path,head)",
}


class LlmAgent:
    name = "llm"

    def __init__(self, fs: FsCorpus, sem, url: str, model: str):
        self.fs = fs
        self.sem = sem
        self.url = url.rstrip("/")
        self.model = model
        self.calls = 0
        self.seen: list[str] = []
        self.tokens = 0

    def _chat(self, msgs) -> str:
        body = json.dumps({"model": self.model, "messages": msgs,
                           "temperature": 0, "max_tokens": 300}).encode()
        req = urllib.request.Request(self.url + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read())
        self.tokens += data.get("usage", {}).get("total_tokens", 0)
        return data["choices"][0]["message"].get("content") or ""

    def _exec(self, tool: str, args: dict) -> str:
        fs = self.fs
        try:
            if tool == "list_directory":
                out = fs.list_directory(args.get("path", "."))
            elif tool == "directory_tree":
                out = fs.directory_tree(args.get("path", "."), int(args.get("max_depth", 3)))
            elif tool == "search_files":
                out = fs.search_files(args["pattern"], args.get("path", "."))
            elif tool == "read_file_range":
                out = fs.read_file_range(args["path"], head=int(args.get("head", 40)))
                cite = None
                for c, p in fs.citation_index().items():
                    if p == args["path"]:
                        cite = c
                if cite and cite not in self.seen:
                    self.seen.append(cite)
            elif tool == "grep_corpus":
                out = fs.grep_corpus(args["pattern"], int(args.get("max_results", 30)), 0)
            elif tool == "multi_grep":
                out = fs.multi_grep(list(args["patterns"]), int(args.get("max_results", 30)), 0)
            else:
                return f"unknown tool {tool}"
        except Exception as e:  # tool errors are observations, not crashes
            return f"error: {e}"
        s = json.dumps(out)
        for c, p in fs.citation_index().items():
            if p in s and c not in self.seen:
                self.seen.append(c)
        return s[:1400]

    def run_arm(self, arm: str, g) -> dict:
        self.calls, self.seen, self.tokens = 0, [], 0
        q = g["query"]
        extra = ""
        if arm == "D":
            sem = self.sem.get(g["id"], [])[:5]
            self.calls += 1
            grep = self._exec("multi_grep", {"patterns": keywords(q)[:6], "max_results": 30})
            self.calls += 1
            extra = (f"\nFirst-step semantic search top5 citations: {sem}\n"
                     f"First-step grep results: {grep}\n")
        sys_prompt = (
            "You find the one CFR section that answers a question, using filesystem tools over a "
            "corpus tree laid out as title-<N>/part-<P>/<title>-cfr-<section>.md with INDEX.md files. "
            f"Available tools: {TOOLS_DOC[arm]}. "
            "Tool argument names are exact: grep_corpus takes {\"pattern\": \"<words from the question>\"}, "
            "multi_grep takes {\"patterns\": [\"<phrase>\", \"<phrase>\"]}, read_file_range takes "
            "{\"path\": \"<path from a tool result>\", \"head\": 40}, search_files takes {\"pattern\": \"*.md\"}. "
            "Every section file starts with frontmatter containing its citation. When a file you read "
            "or a search result matches the question topic, answer immediately with its citation. "
            "Reply with ONLY one JSON object per turn: {\"tool\": \"<name>\", \"args\": {...}} to call a "
            "tool, or {\"answer_citation\": \"7 CFR 273.9\"} when you have found the section. No other text.")
        msgs = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Question: {q}{extra}"}]
        commit = None
        while self.calls < BUDGET:
            try:
                reply = self._chat(msgs)
            except Exception as e:
                return {"commit": None, "calls": self.calls, "seen": self.seen,
                        "ranked_citations": None, "error": str(e)[:200], "tokens": self.tokens}
            m = re.search(r"\{.*\}", reply, re.S)
            if not m:
                msgs.append({"role": "user", "content": "Reply with only the JSON object."})
                continue
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                msgs.append({"role": "user", "content": "That was not valid JSON. Reply with only the JSON object."})
                continue
            if "answer_citation" in obj:
                commit = str(obj["answer_citation"]).strip()
                break
            if "tool" in obj:
                self.calls += 1
                obs = self._exec(str(obj["tool"]), dict(obj.get("args") or {}))
                msgs.append({"role": "assistant", "content": m.group(0)})
                msgs.append({"role": "user", "content": f"Tool result: {obs}"})
                continue
            msgs.append({"role": "user", "content": "Use a tool or give answer_citation."})
        if commit is None and self.seen:
            from collections import Counter
            commit = Counter(self.seen).most_common(1)[0][0]
        if commit is not None and not CITATION_RE.fullmatch(commit.strip()):
            m = CITATION_RE.search(commit)
            if m:
                commit = f"{m.group(1)} CFR {m.group(2)}"
        return {"commit": commit, "calls": self.calls, "seen": list(self.seen),
                "ranked_citations": None, "tokens": self.tokens}


# ------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["scripted", "llm"], default="scripted")
    ap.add_argument("--llm-url", default="http://localhost:1234/v1")
    ap.add_argument("--llm-model", default="")
    ap.add_argument("--arms", default="A,B,C,D")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--golden", default=str(Path(__file__).parent / "eval.json"))
    ap.add_argument("--fs-root", default=str(ROOT / "fs-corpus"))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--semantic-cache", default=str(Path(__file__).parent / "fs_semantic_cache.jsonl"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    golden = json.loads(Path(args.golden).read_text())
    if args.limit:
        golden = golden[: args.limit]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_path = Path(args.out) if args.out else Path(__file__).parent / (
        f"fs_eval_{args.strategy}{'_smoke' if args.limit else ''}.jsonl")
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["id"]))

    fs = FsCorpus(args.fs_root)
    sem = {}
    if "A" in arms or "D" in arms:
        sem = semantic_rankings(golden, Path(args.semantic_cache), Path(args.data_dir))

    strat = None
    if args.strategy == "llm":
        strat = LlmAgent(fs, sem, args.llm_url, args.llm_model)

    with out_path.open("a") as f:
        for g in golden:
            for arm in arms:
                if (arm, g["id"]) in done:
                    continue
                t0 = time.time()
                if arm == "A":
                    ranked = sem.get(g["id"], [])
                    rank = ranked.index(g["expected_citation"]) + 1 if g["expected_citation"] in ranked else 999
                    rec = {"arm": "A", "id": g["id"], "type": g["type"],
                           "gold": g["expected_citation"], "rank": rank,
                           "ranked_citations": ranked, "calls": 1,
                           "commit": ranked[0] if ranked else None,
                           "success": bool(ranked and ranked[0] == g["expected_citation"]),
                           "gold_seen": rank <= 10, "seconds": round(time.time() - t0, 2),
                           "strategy": args.strategy, "model": args.llm_model or "scripted"}
                else:
                    if args.strategy == "scripted":
                        s = Scripted(fs, sem)
                        fn = {"B": s.arm_b, "C": s.arm_c, "D": s.arm_d}[arm]
                        r = fn(g)
                    else:
                        r = strat.run_arm(arm, g)
                    ranked = r.get("ranked_citations") or []
                    rank = ranked.index(g["expected_citation"]) + 1 if g["expected_citation"] in ranked else None
                    rec = {"arm": arm, "id": g["id"], "type": g["type"],
                           "gold": g["expected_citation"], "rank": rank,
                           "ranked_citations": ranked, "calls": r["calls"],
                           "commit": r["commit"],
                           "success": r["commit"] == g["expected_citation"],
                           "gold_seen": g["expected_citation"] in (r.get("seen") or []),
                           "seconds": round(time.time() - t0, 2),
                           "strategy": args.strategy, "model": args.llm_model or "scripted",
                           "tokens": r.get("tokens", 0), "error": r.get("error", "")}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{arm}] #{g['id']} {g['type']:10s} success={rec['success']} "
                      f"calls={rec['calls']} commit={rec['commit']}", flush=True)

    # summary of everything in the checkpoint file for the requested arms
    recs = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r["arm"] in arms and (not args.limit or r["id"] in {g["id"] for g in golden})]
    print(f"\n== summary ({args.strategy}{', model=' + args.llm_model if args.llm_model else ''}) ==")
    for arm in arms:
        sub = [r for r in recs if r["arm"] == arm]
        if not sub:
            continue
        succ = sum(r["success"] for r in sub) / len(sub)
        seen = sum(r["gold_seen"] for r in sub) / len(sub)
        calls = sum(r["calls"] for r in sub) / len(sub)
        line = f"arm {arm}: n={len(sub)} success={succ:.2f} gold_seen={seen:.2f} mean_calls={calls:.1f}"
        if arm == "A" or any(r["rank"] for r in sub):
            for k in (1, 3, 5):
                rk = sum(1 for r in sub if r["rank"] and r["rank"] <= k) / len(sub)
                line += f" R@{k}={rk:.2f}"
        print(line)
        for t in ("exact", "natural", "paraphrase"):
            s2 = [r for r in sub if r["type"] == t]
            if s2:
                print(f"   {t:10s} n={len(s2):2d} success={sum(r['success'] for r in s2)/len(s2):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
