---
name: merge-upstream
description: Use when asked to sync, update or merge the fork with upstream ComfyUI (Comfy-Org/ComfyUI master), or to check how far behind upstream it is.
---

# Merge upstream ComfyUI

Upstream comes in through a merge commit on a branch and a pull request into the fork's `master`. Never rebase or squash it: the next merge needs the shared history.

## 1. See what is coming

Commit or stash other work first. Use the branch the session was given, or `sync-upstream`.

```bash
git remote get-url upstream || git remote add upstream https://github.com/Comfy-Org/ComfyUI.git
git fetch origin master && git fetch upstream master
git switch -C <branch> origin/master
git log --oneline HEAD..upstream/master
base=$(git merge-base HEAD upstream/master)
comm -12 <(git diff --name-only $base HEAD | sort) <(git diff --name-only $base upstream/master | sort)
```

`switch -C` resets the branch: check first that it holds no unmerged work. The last command lists the files both sides changed. Read those closely, also when git merges them without a conflict. If the log is empty, say the fork is up to date and stop.

## 2. Merge

```bash
git merge --no-ff --no-commit upstream/master
```

For each conflict, find out why the fork changed the lines (`git log -p $base..HEAD -- <file>`), then:

| Case | Do |
|---|---|
| `README.md` | Keep the fork's (`git checkout --ours README.md`). Note new install steps or flags for the pull request |
| Upstream fixed the same bug | Take upstream's version and drop the fork's copy. Keep the fork's test and point it at upstream's code |
| Both extended a list (nodes, model classes, CLIP types) | Keep every entry |
| Both changed the same code for different reasons | Keep both behaviours, the fork's part as small as possible |
| Keeping both is not possible | Ask which one wins |

Then look at what is left of the fork in the shared files: `git diff upstream/master -- <file>`. A fork feature that vanished without a reason is a bad merge.

## 3. Check

Run every check in `CLAUDE.md`. If `requirements.txt` changed, install it first. For a failing test, run the same test on `origin/master` and on `upstream/master` in a worktree to see where the failure comes from.

If a fork feature was dropped because upstream has it now, update the README table.

## 4. Commit and open the pull request

Subject: `Merge upstream ComfyUI master (<short sha>, v<version>)`, with the version only when it changed. The body names each conflict and how it was solved. No AI co-author trailer.

The pull request says:
- how many upstream commits, up to which sha and version
- each conflict and its resolution
- fork changes that were dropped or adapted
- the checks run, and what was not tested on a GPU
- whether `requirements.txt` changed, because the install then needs `pip install -r requirements.txt` and a restart

Merge it with a merge commit once the checks pass. Updating the running ComfyUI is a separate step: ask first.
