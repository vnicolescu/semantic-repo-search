<p align="center">
  <img src="docs/readme/hero.png" alt="Repo Search: a question as a point among the passages of a repository, its nearest passages lit, and a ranked list of three files." width="100%">
</p>

# Repo Search

One Python script that lets you ask a git repository a question in a full sentence. It searches by keyword and by meaning, merges the two lists, and prints the passages with their file and line. Everything runs on your Mac.

```bash
cd examples
python3 ../search.py --config semantic-search.json "when did a customer change the spec after seeing something clickable"
```

With the model installed, the first result is:

```
 1. [acme] examples/clients/acme/demo-feedback.md:1  · Acme Holdings, feedback after the first demo
    Once Maria could click through the prototype, she rewrote half the specification in one afternoon. …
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

## A routine: the nightly index

New files are found by keyword at once. Their embeddings are made at night. During the day a search embeds what is waiting only when that is at most 400 passages, so a large batch of new files never makes a search slow.

`search-index.plist.template` is that job for macOS. Fill in the four placeholders, save it as `~/Library/LaunchAgents/local.semantic-repo-search.index.plist`, and load it:

```bash
launchctl load ~/Library/LaunchAgents/local.semantic-repo-search.index.plist
```

It runs `search.py index` at 03:30. On any other scheduler the job is one line:

```
30 3 * * *  cd /path/to/your-repo && python3 /path/to/semantic-repo-search/search.py index
```

The job reads your files and writes only inside the index folder. It runs no model that talks to anyone.

## As a Claude Code plugin

The repository is also a plugin. It adds one skill, `repo-search`, which tells Claude when to search by meaning and to open the file before it answers.

```bash
claude --plugin-dir /path/to/semantic-repo-search
```

## Settings

An optional `.semantic-search.json` at the root of your repository. Every key is optional, and `search.config.example.json` shows them: where the index lives, which file types to read, what to leave out, a different model, and labels.

Labels are for a repository that holds several clients' material. A folder such as `clients/acme/` gives its files the label `acme`, and `--scope acme` keeps a search inside that client and your own files. Labels are set when the index is built. After you change them, delete `.search-index/` and run `index` again.

The script can also search Claude Code session transcripts. That is off unless you ask for it on the command line with `--transcripts`, or in a settings file that you name yourself with `--config`.

## Searching a repository you did not write

You will run this on repositories you cloned, and a repository can carry its own `.semantic-search.json`. So a settings file found inside the repository is held to that repository.

- **It cannot make the tool run a program.** The interpreter for the embedding model comes from your environment (`SEMANTIC_SEARCH_PYTHON`) or the default path, never from a settings file.
- **It cannot reach outside.** It cannot add your transcripts, and it cannot move the index or the label folder out of the repository. The tool prints one line for each key it ignored.
- **A query cannot inject anything.** Every term is quoted before it reaches the full-text index, and all SQL uses parameters.
- **The tool never writes into the repository's files.** It writes only inside the index folder, which is readable by your user alone.

One more thing follows from what a search result is. **A passage is text from a file, and in a repository you did not write, someone else wrote that file.** If an agent reads the results, it is reading their words. The skill tells it to treat a passage as quoted data and to report an instruction it finds there. That is a request to a model. The dependable guard is the usual one: an agent that searches material from other people should not be able to edit files or send anything without you.

## What has been run

On the invented corpus in `examples/`, on an M-series Mac:

- The 22 tests pass (`python3 -m unittest discover -s tests`). They cover the index, the settings rules above, the output, and the launcher.
- Keyword mode with no model installed: the right file first.
- Hybrid and meaning modes with the default model: the right file first on each query tried.
- The four test questions in `examples/search-test-questions.yaml`: keyword alone found 2 of 4 in the top five, hybrid found 4 of 4. Four questions is a smoke test, and I do not read it as a benchmark.
- `claude plugin validate`: passed, with a warning for a missing icon.

Not run: the setup commands above on a clean machine, the scheduled job loaded into launchd, transcript search on real transcripts, and anything on Intel or Linux.

## Limits

- It reads only files that git tracks. Add a new file with `git add` and it is found.
- Text only: `.md`, `.txt` and `.yaml` by default. It does not read PDFs or images.
- Meaning search is Apple Silicon only.
- An `exclude` pattern in a settings file is a regular expression, and a badly written one can make indexing slow.
- It returns passages. The answer is in the file.

## Licence

MIT.
