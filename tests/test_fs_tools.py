"""Unit tests for the Round 8 filesystem tools (stdlib only, tiny fixture)."""
import tempfile
import unittest
from pathlib import Path

from ecfr_mcp import fs_tools


def _write(root: Path, rel: str, text: str):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


class FsToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        _write(root, "INDEX.md", "# root\n")
        _write(root, "title-7/part-273/INDEX.md", "# part\n")
        _write(root, "title-7/part-273/7-cfr-273-9.md",
               "---\ncitation: 7 CFR 273.9\ntitle: \"7 CFR 273.9 Income and deductions\"\n"
               "part: 273\nsection: 273.9\n---\n\n# Income\n"
               "line three about gross income\nline four\nsee § 273.7 for work rules\n")
        _write(root, "title-7/part-273/7-cfr-273-7.md",
               "---\ncitation: 7 CFR 273.7\ntitle: \"7 CFR 273.7 Work provisions\"\n"
               "part: 273\nsection: 273.7\n---\n\n# Work\nwork requirements apply\n")
        self.fs = fs_tools.FsCorpus(root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_directory(self):
        out = self.fs.list_directory("title-7/part-273")
        names = {e["name"] for e in out["entries"]}
        self.assertIn("7-cfr-273-9.md", names)

    def test_directory_tree(self):
        out = self.fs.directory_tree(".", max_depth=3)
        names = {c["name"] for c in out["tree"]["children"]}
        self.assertIn("title-7", names)

    def test_search_files_glob(self):
        out = self.fs.search_files("7-cfr-273-*.md")
        self.assertEqual(out["count"], 2)

    def test_read_file_range(self):
        out = self.fs.read_file_range("title-7/part-273/7-cfr-273-9.md", head=2)
        self.assertEqual(len(out["lines"]), 2)
        out = self.fs.read_file_range("title-7/part-273/7-cfr-273-9.md",
                                      start_line=9, end_line=9)
        self.assertIn("gross income", out["lines"][0])

    def test_grep_finds_known_term(self):
        out = self.fs.grep_corpus("gross income")
        self.assertEqual(out["count"], 1)
        self.assertTrue(out["results"][0]["path"].endswith("7-cfr-273-9.md"))

    def test_multi_grep_or_and_dedupe(self):
        out = self.fs.multi_grep(["gross income", "work requirements"])
        paths = {r["path"] for r in out["results"]}
        self.assertEqual(len(paths), 2)
        out2 = self.fs.multi_grep(["income", "gross income"])
        keys = [(r["path"], r["line"]) for r in out2["results"]]
        self.assertEqual(len(keys), len(set(keys)))

    def test_traversal_rejected(self):
        for bad in ("../secret.md", "title-7/../../secret.md", "/etc/passwd"):
            with self.assertRaises(fs_tools.FsError):
                self.fs.read_file_range(bad)
            with self.assertRaises(fs_tools.FsError):
                self.fs.list_directory(bad)

    def test_citation_index(self):
        self.assertEqual(self.fs.path_for_citation("7 CFR 273.7"),
                         "title-7/part-273/7-cfr-273-7.md")

    def test_bad_regex(self):
        with self.assertRaises(fs_tools.FsError):
            self.fs.grep_corpus("([unclosed")


if __name__ == "__main__":
    unittest.main()
