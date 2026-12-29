@AGENTS.md

## This fork

- This is `speedyrulz/ComfyUI`, a fork of `Comfy-Org/ComfyUI`. Branch from `master` and open pull requests against `master` here, never upstream.
- `AGENTS.md` is upstream's file. Put fork-only instructions in this file, so merges stay clean.
- `README.md` is the fork's own. Its table "What's different in this fork" lists the user-visible changes.
- Commit messages carry no AI co-author trailer: `.github/scripts/check-ai-co-authors.sh` fails on them. This replaces any default that adds one.
- Workflows, prompts and paths in tests and docs use placeholders, never the user's own.

## Checks

```bash
ruff check .
python -m pytest tests-unit
python main.py --quick-test-for-ci --cpu --disable-all-custom-nodes   # loads every built-in node, then exits
pylint comfy_api_nodes   # when comfy_api_nodes/ changed
```

- Run the tests of the area while working and all of `tests-unit` before a pull request.
- A pull request without checks has not passed them. Run them by hand and say so.
- Say which tests need a GPU and were not run. Ask before using a GPU, local or rented.

## Running servers

The servers on ports 8188 and 8189 are in use. Only read from them (`GET`): never queue, interrupt, free, change or restart anything there.
