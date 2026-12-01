# Search: usage guide

One script searches every tracked `.md`, `.txt` and `.yaml` file in the repo and, if you point it at them, what was typed and said in the Claude Code session transcripts. Keywords first, embeddings (search by meaning) second, the two lists fused. Everything runs on your Mac.

## Ask a question

```bash
python3 search.py "what did we decide about the release date"
```

Ask the way you would say it. A full sentence works better than two keywords, because the meaning half reads the whole sentence. A question in another language can find English files.

Each result is one passage:

```
 1. [acme] clients/acme/notes/…md:41  · the section heading
    the first 260 characters of the passage
```

The label in brackets says whose material it is: a folder name under `labels.folder` in the settings file (say `clients/acme/` gives `acme`), `mixed` (a session that names two labels), or `own` (everything else). A session result shows the transcript file and its line.

## Options

| To | Add |
|---|---|
| see more results | `-n 20` |
| stay inside one label plus your own material | `--scope acme` (several: `--scope acme,northwind`) |
| exact names, IDs, dates; no model, 0.02 s | `--mode keyword` |
| meaning only, for a fuzzy or pattern question | `--mode vector` |
| hand the results to a script or a session | `--json` |

## Which mode for what

- **You know a word that is in the file** (a name, a task ID, a file name, a date): `--mode keyword`.
- **You remember what it was about, not how it was worded:** the default.
- **A pattern across labels** ("times a customer finished the spec once they had something to click on"): the default or `--mode vector`, with `-n 20`, and read the labels to see how many appear.

## Upkeep

There is none in normal use. Each query re-reads the files that changed since the last one, so a new file is found by keyword at once. A session still being written is re-read at most every ten minutes.

New passages get their embedding at night: a scheduled job runs `search.py index` at 03:30 (launchd, label `local.semantic-repo-search.index`; fill in `search-index.plist.template`). During the day a query embeds what is waiting only when that is at most 400 passages; above that the new passages are found by keyword only until the night's run.

| To | Run |
|---|---|
| see what is indexed | `python3 search.py status` |
| rebuild after a large change (many new files) | `python3 search.py index` |
| start over | delete `.search-index/index-*.sqlite` and `vec-*`, then `index` (the stored vectors are reused, so this takes seconds) |
| re-run the question test | `python3 search.py eval examples/search-test-questions.yaml --models harrier-0.6b` |

## What it cannot do

- See files that git does not track: it reads `git ls-files`.
- Read PDFs, images, mail or other repos.
- Say which version of a thing is the current one.
- Replace reading: it returns passages, and the answer is in the file.

## When it misses

Add the question and the file that should have come up to a questions file like `examples/search-test-questions.yaml`. That file is how a change to the tool is judged.
