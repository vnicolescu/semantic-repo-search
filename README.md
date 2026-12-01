<p align="center">
  <img src="docs/readme/hero.png" alt="Repo Search: a question as a point among the passages of a repository, its nearest passages lit, and a ranked list of three files." width="100%">
</p>

# Repo Search

One Python script that lets you ask a git repository a question in a full sentence. It searches by keyword and by meaning, merges the two lists, and prints the passages with their file and line. Everything runs on your Mac.

```bash
cd examples
python3 ../search.py --config semantic-search.json "when did a customer change the spec after seeing something clickable"
```

```
 1. [acme] examples/clients/acme/demo-feedback.md:1  · Demo feedback
    the first 260 characters of the passage
```

I keep my work in a repository of plain text: notes, plans, client files, logs. `grep` finds a word I remember. It does not find the thing I remember only by what it was about. This does, and it is small enough to read: SQLite's full-text index for the keywords, a local embedding model for the meaning, and reciprocal rank fusion to merge the two.

## Quick start

Keyword search needs Python 3 and git, and nothing else. The script reads only the files that git tracks, so run it inside a git repository, on files you have added.

```bash
git clone https://github.com/vnicolescu/semantic-repo-search.git
cd your-repo
python3 /path/to/semantic-repo-search/search.py --mode keyword "invoice dispute"
echo .search-index/ >> .gitignore
```

Search by meaning needs a Mac with Apple Silicon, because the embedding model runs on MLX.

```bash
python3 -m venv ~/.local/share/semantic-repo-search/venv
~/.local/share/semantic-repo-search/venv/bin/pip install mlx-embeddings numpy pyyaml
python3 /path/to/semantic-repo-search/search.py index     # downloads the model on first use
python3 /path/to/semantic-repo-search/search.py "what did we decide about the release date"
```

If the model is not installed the script says "keyword results only" and keeps working.

How to ask, the options and the modes are in [SEARCH.md](SEARCH.md).

## The routine

New files are found by keyword at once. Their embeddings are made at night by a scheduled job. `search-index.plist.template` is that job for macOS: fill in the four placeholders, save it under `~/Library/LaunchAgents/`, and load it with `launchctl`. It runs `search.py index` at 03:30.

## As a Claude Code plugin

The repository is also a plugin. It adds one skill, `repo-search`, which tells Claude when to search by meaning and to open the file before it answers.

```bash
claude --plugin-dir /path/to/semantic-repo-search
```

## Settings

An optional `.semantic-search.json` in your repository. The example above passes the one in `examples/` with `--config`. Every key is optional, and `search.config.example.json` shows them all: where the index lives, which file types to read, what to leave out, a different model, and labels.

Labels are for a repository that holds several clients' material. A folder such as `clients/acme/` gives its files the label `acme`, and `--scope acme` keeps a search inside that client and your own files. Labels are set when the index is built. After you change them, delete `.search-index/` and run `index` again.

The script can also search Claude Code session transcripts if you give it their location. That is off by default.

## What has been run

On the invented corpus in `examples/`, on an M-series Mac:

- Keyword mode with no model installed: the right file first.
- Hybrid and meaning modes with the default model: the right file first on each query tried.
- The four test questions in `examples/search-test-questions.yaml`: keyword alone found 2 of 4 in the top five, hybrid found 4 of 4. Four questions is a smoke test, and I do not read it as a benchmark.
- `claude plugin validate`: passed, with warnings for a missing author and icon.

Not run: the setup commands above on a clean machine, the scheduled job, transcript search in this copy, and anything on Intel or Linux.

## Limits

- It reads only files that git tracks. Add a new file with `git add` and it is found.
- Text only: `.md`, `.txt` and `.yaml` by default. It does not read PDFs or images.
- Meaning search is Apple Silicon only.
- It returns passages. The answer is in the file.

## Licence

MIT.
