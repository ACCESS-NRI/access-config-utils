---
name: git-workflow
description: The git workflow of access-config-utils (OneFlow, with one long-lived branch, main). Use when starting a branch, choosing the base of a pull request, signing commits, bringing a branch up to date with its base, taking in a commit someone else pushed to it, merging a pull request, or when a release branch, a hotfix branch or a tag comes up.
---

# The git workflow

From release 1.0.0 on, the project follows
[OneFlow](https://www.endoflineblog.com/oneflow-a-git-branching-model-and-workflow), in its variant
with one long-lived branch, `main`. Branches and releases in `AGENTS.md` holds the rules and the
rulesets that enforce them. The contributing page of the developer guide
(`documentation/docs/pages/developer-guide/contributing.md`) gives people the commands. This guide
says what an agent does at each step. The guides to opening and reviewing a pull request
([`skills/create-pr/SKILL.md`](../create-pr/SKILL.md),
[`skills/review-pr/SKILL.md`](../review-pr/SKILL.md)) leave all of it to this one.

## Branch and base

Work on a feature branch, or on the branch your harness names. Its name is free, except for the
prefixes `release/` and `hotfix/`. It starts from the tip of the branch its pull request goes
into, its base:

- `main`, for a change to the next release;
- `release/<version>`, for a fix that a release being prepared needs;
- `hotfix/<version>`, for a fix to a published release, once a repository admin has cut that
  branch.

```bash
git fetch origin
git switch -c <branch> origin/<base>
```

Never commit to a base itself.

## Commits

Every base takes only signed commits. Sign each commit (`git commit -S`), unless
`commit.gpgsign` already does.

## Bringing a branch up to date

The ruleset of every base requires a pull request's branch to be up to date with its base before
it merges. `semi_linear_history.yml` fails a branch that contains a merge commit. Bring the branch
up to date by rebasing it onto its base:

```bash
base=$(gh api repos/ACCESS-NRI/access-config-utils/pulls/<n> --jq .base.ref)
git fetch origin
git rebase -S origin/$base
git push --force-with-lease --force-if-includes
```

A rebase makes new commits, so `-S` signs them unless `commit.gpgsign` already does. Never merge
the base into the branch, and never use the "Update branch" button, which adds a merge commit by
default.

If a push is refused because the branch on GitHub holds a commit you lack, such as a suggestion
committed from the review, take it in with `git pull --rebase -S` and push again. Never force
over it.

This is for a feature branch only. A release or hotfix branch is never rebased, and refuses a
force-push from anyone.

## Merging

A pull request is merged with a merge commit, whatever its base, never squashed or rebased. That
keeps the history of `main` semi-linear, and the ruleset of a release or hotfix branch allows no
other method.

```bash
gh api -X PUT repos/ACCESS-NRI/access-config-utils/pulls/<n>/merge \
    -f merge_method=merge -f sha=<head sha>
```

The ruleset of `main` holds for everyone. Repository admins bypass `release and hotfix changes`,
and an agent often runs with an admin's token, so GitHub may merge a pull request into a release
or hotfix branch that is behind its base, has a failing check or has a thread left open. What
the guide to opening a pull request requires before a merge holds all the same.

## What is never an agent's

The rulesets leave these steps to a repository admin, and Branches and releases in `AGENTS.md`
says when each is taken. Where one comes up, tell the user, and don't take it:

- creating a release or hotfix branch;
- pushing a `v*` tag, which publishes the release on PyPI and anaconda;
- merging `main` into a release branch, which waits for its tag, or a release branch into a
  hotfix branch whose pull request was retargeted to it;
- committing to a hotfix branch directly;
- deleting a release or hotfix branch once it is merged back.

The pull request of a release or hotfix branch into `main` is the user's too, since it releases
what the branch holds.
