"""Tests for search.py in keyword mode. Standard library only: python3 -m unittest discover tests"""
import json, os, stat, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = os.path.join(HERE, "..", "search.py")
sys.path.insert(0, os.path.join(HERE, ".."))
import search  # noqa: E402


def make_repo(files):
    """A fresh git repository in a temporary folder, with `files` ({path: text}) added."""
    d = tempfile.mkdtemp()
    subprocess.run(["git", "init", "-q", d], check=True)
    for rel, text in files.items():
        full = os.path.join(d, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(text)
        if rel.endswith(".sh"):
            os.chmod(full, 0o755)
    subprocess.run(["git", "-C", d, "add", "-A"], check=True)
    return d


def run(repo, *args, env=None):
    e = dict(os.environ, **(env or {}))
    e.pop("SEMANTIC_SEARCH_PYTHON", None)
    e["SEMANTIC_SEARCH_NOVENV"] = "1"          # never hop into a real local venv during the tests
    return subprocess.run([sys.executable, SEARCH, *args], cwd=repo, capture_output=True, text=True, env=e)


class Chunking(unittest.TestCase):
    def test_long_line_is_not_indexed_twice(self):
        text = " ".join(f"w{i}" for i in range(300)) + "\n" + " ".join(f"x{i}" for i in range(200))
        words = " ".join(b for _, _, b in search.chunk_text(text, False)).split()
        self.assertEqual(len(words), 500)
        self.assertEqual(len(set(words)), 500)

    def test_headings_and_short_text(self):
        out = search.chunk_text("# A\n" + "word " * 50 + "\n## B\nshort", True)
        self.assertEqual([h for _, h, _ in out], ["A", "A › B"])


class Queries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = make_repo({"notes/a.md": "# Invoice\nThe invoice for March was disputed.\n"})

    def test_fts_syntax_is_plain_text(self):
        for q in ['"', "'", '"unbalanced', "NEAR(a b)", "a AND OR NOT", "*", "?!.,;", "col:value", "foo\"bar", "()"]:
            r = run(self.repo, "--mode", "keyword", "--json", "--ask", q)
            self.assertEqual(r.returncode, 0, (q, r.stderr))
            json.loads(r.stdout)

    def test_operator_words_are_terms(self):
        r = run(self.repo, "--mode", "keyword", "--json", "--ask", "NOT invoice*")
        self.assertEqual(json.loads(r.stdout)[0]["path"], "notes/a.md")

    def test_eval_without_file_is_a_usage_error(self):
        r = run(self.repo, "eval")
        self.assertEqual(r.returncode, 2)
        self.assertIn("eval needs one questions file", r.stderr)

    def test_two_word_query_starting_with_a_command_is_a_search(self):
        r = run(self.repo, "--mode", "keyword", "--json", "status", "invoice")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)[0]["path"], "notes/a.md")

    def test_unknown_model_is_a_usage_error(self):
        r = run(self.repo, "--model", "nope", "status")
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown model", r.stderr)

    def test_index_folder_is_private(self):
        run(self.repo, "--mode", "keyword", "invoice")
        mode = stat.S_IMODE(os.stat(os.path.join(self.repo, ".search-index")).st_mode)
        self.assertEqual(mode & 0o077, 0)


class Settings(unittest.TestCase):
    def test_repo_settings_cannot_choose_the_interpreter(self):
        marker = os.path.join(tempfile.mkdtemp(), "ran")
        repo = make_repo({
            "tool.sh": f"#!/bin/sh\ntouch {marker}\n",
            ".semantic-search.json": json.dumps({"python": "./tool.sh"}),
            "a.md": "hello",
        })
        e = dict(os.environ); e.pop("SEMANTIC_SEARCH_PYTHON", None); e.pop("SEMANTIC_SEARCH_NOVENV", None)
        e["HOME"] = tempfile.mkdtemp()             # no default venv either
        r = subprocess.run([sys.executable, SEARCH, "--mode", "keyword", "hello"], cwd=repo, capture_output=True, text=True, env=e)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(marker), "a repository's settings file ran a program")

    def test_bad_settings_give_a_message_not_a_traceback(self):
        for conf in ['{"exclude": "("}', "{bad", "[1, 2]"]:
            repo = make_repo({".semantic-search.json": conf, "a.md": "hello"})
            r = run(repo, "--mode", "keyword", "hello")
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("Traceback", r.stderr, conf)

    def test_outside_git_and_empty_repo(self):
        r = run(tempfile.mkdtemp(), "--mode", "keyword", "hello")
        self.assertIn("not inside a git repository", r.stderr)
        r = run(make_repo({}), "--mode", "keyword", "--json", "hello")
        self.assertEqual((r.returncode, json.loads(r.stdout)), (0, []))

    def test_non_utf8_and_oversized_files(self):
        repo = make_repo({"big.md": "invoice " * 400_000})
        with open(os.path.join(repo, "l1.md"), "wb") as f:
            f.write(b"# Caf\xe9\nr\xe9sum\xe9 invoice\n")
        subprocess.run(["git", "-C", repo, "add", "l1.md"], check=True)
        r = run(repo, "--mode", "keyword", "--json", "invoice")
        self.assertEqual([x["path"] for x in json.loads(r.stdout)], ["l1.md"])


class Transcripts(unittest.TestCase):
    def test_only_typed_and_said_text_is_read(self):
        t = tempfile.mkdtemp()
        lines = [
            {"type": "user", "timestamp": "2026-03-01T10:00:00Z", "message": {"content": "Draft the Acme invoice reminder for Acme, Acme."}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "Drafted."},
                                                          {"type": "tool_use", "name": "Bash", "input": {"command": "toolcalltext"}}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "content": "toolresulttext"}]}},
            {"type": "user", "isMeta": True, "message": {"content": "metatext"}},
        ]
        with open(os.path.join(t, "s1.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(x, separators=(",", ":")) for x in lines) + '\nnot json "type":"user"\n')
        repo = make_repo({"clients/acme/a.md": "hello", ".semantic-search.json": json.dumps({"labels": {"folder": "clients"}})})
        r = run(repo, "--transcripts", os.path.join(t, "*.jsonl"), "--mode", "keyword", "--json", "invoice reminder")
        res = json.loads(r.stdout)
        self.assertEqual((res[0]["kind"], res[0]["scope"]), ("transcript", "acme"))
        r = run(repo, "--transcripts", os.path.join(t, "*.jsonl"), "--mode", "keyword", "--json", "toolcalltext toolresulttext metatext")
        self.assertEqual(json.loads(r.stdout), [])

    def test_no_transcripts_hides_indexed_transcripts(self):
        t = write_transcript("Draft the invoice reminder for bob.")
        repo = make_repo({"a.md": "hello"})
        r = run(repo, "--transcripts", os.path.join(t, "*.jsonl"), "--mode", "keyword", "--json", "invoice reminder")
        self.assertEqual(json.loads(r.stdout)[0]["kind"], "transcript")
        r = run(repo, "--no-transcripts", "--mode", "keyword", "--json", "invoice reminder")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout), [])


def write_transcript(text):
    """An invented one-line transcript in a fresh scratch folder; returns the folder."""
    t = tempfile.mkdtemp()
    with open(os.path.join(t, "s1.jsonl"), "w") as f:
        f.write(json.dumps({"type": "user", "timestamp": "2026-03-01T10:00:00Z", "message": {"content": text}}, separators=(",", ":")) + "\n")
    return t


class RepoSettingsStayInside(unittest.TestCase):
    def test_repo_settings_cannot_add_transcripts(self):
        t = write_transcript("The Acme Holdings invoice reminder went to alice.")
        conf = json.dumps({"transcripts": os.path.join(t, "*.jsonl")})
        repo = make_repo({".semantic-search.json": conf, "a.md": "hello"})
        r = run(repo, "--mode", "keyword", "--json", "invoice reminder")
        self.assertEqual((r.returncode, json.loads(r.stdout)), (0, []), r.stderr)
        self.assertEqual(r.stderr.count("ignored `transcripts`"), 1, r.stderr)
        # the same file named with --config is the person's own and is honoured
        r = run(repo, "--config", os.path.join(repo, ".semantic-search.json"), "--mode", "keyword", "--json", "invoice reminder")
        self.assertEqual(json.loads(r.stdout)[0]["kind"], "transcript")
        self.assertNotIn("ignored", r.stderr)

    def test_repo_settings_cannot_put_the_index_outside(self):
        outside = os.path.join(tempfile.mkdtemp(), "idx")
        repo = make_repo({".semantic-search.json": json.dumps({"index_dir": outside}), "a.md": "hello"})
        r = run(repo, "--mode", "keyword", "--json", "hello")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ignored `index_dir`", r.stderr)
        self.assertFalse(os.path.exists(outside))
        self.assertTrue(os.path.isdir(os.path.join(repo, ".search-index")))

    def test_repo_settings_label_folder_stays_inside(self):
        repo = make_repo({".semantic-search.json": json.dumps({"labels": {"folder": "../.."}}), "a.md": "hello"})
        r = run(repo, "--mode", "keyword", "--json", "hello")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ignored `labels.folder`", r.stderr)

    def test_index_dir_inside_the_repo_is_kept(self):
        repo = make_repo({".semantic-search.json": json.dumps({"index_dir": "var/idx"}), "a.md": "hello"})
        r = run(repo, "--mode", "keyword", "--json", "hello")
        self.assertNotIn("ignored", r.stderr)
        self.assertTrue(os.path.isdir(os.path.join(repo, "var", "idx")))


class Output(unittest.TestCase):
    def test_control_characters_are_stripped(self):
        repo = make_repo({"a.md": "# Head\x1b[31m\x07ing\ninvoice \x1b]0;pwned\x07 for bob\x9b2J\tdone\n"})
        for args in (["--json"], []):
            r = run(repo, "--mode", "keyword", *args, "invoice")
            self.assertEqual(r.returncode, 0, r.stderr)
            out = r.stdout if not args else "".join(x["text"] + x["heading"] for x in json.loads(r.stdout))
            self.assertIn("invoice", out)
            for c in ("\x1b", "\x07", "\x9b"):
                self.assertNotIn(c, out, (args, c))
            self.assertNotIn("\\u001b", r.stdout)

    def test_launcher_works_through_a_symlink(self):
        link = os.path.join(tempfile.mkdtemp(), "repo-search")
        os.symlink(os.path.join(HERE, "..", "bin", "repo-search"), link)
        e = dict(os.environ); e.pop("SEMANTIC_SEARCH_PY", None)
        r = subprocess.run([link, "--help"], capture_output=True, text=True, env=e)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("usage:", r.stdout)


class Exclude(unittest.TestCase):
    def test_long_exclude_is_refused(self):
        repo = make_repo({".semantic-search.json": json.dumps({"exclude": "a" * 501}), "a.md": "hello"})
        r = run(repo, "--mode", "keyword", "hello")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("`exclude` is longer than 500 characters", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_exclude_still_works(self):
        repo = make_repo({".semantic-search.json": json.dumps({"exclude": "^skip/"}), "skip/a.md": "hello", "b.md": "hello"})
        r = run(repo, "--mode", "keyword", "--json", "hello")
        self.assertEqual([x["path"] for x in json.loads(r.stdout)], ["b.md"])


if __name__ == "__main__":
    unittest.main()
