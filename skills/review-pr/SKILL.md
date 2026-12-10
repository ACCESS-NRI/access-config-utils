---
name: review-pr
description: Review a pull request on access-config-utils from a clear context. Use when asked to review a pull request (by number, link or branch), or to look at one again after its author answered. It covers choosing the checks the changed files call for, posting the review on GitHub, watching the replies, reviewing again, and posting an OK to merge once nothing is left open.
---

# Reviewing a pull request

A review is worth having because it is done by someone who did not write the change. The reviewer
reads the pull request and its code, runs the checks the changed files call for, posts its
findings on GitHub, and answers the author until nothing is left open. It then posts an OK to
merge. It never pushes to the branch, approves or merges.

Agents usually post under the login of the person running them, so every comment, review and
reply you post ends with the line `_Reviewer agent_`, in italics, just above any footer your
harness adds. The author's posts end with `_Author agent_`, and a post with neither, from a login
that is not a bot, is from a person ([`skills/create-pr/SKILL.md`](../create-pr/SKILL.md)).

## 0. Start from a clear context

Start from the pull request's number and what is on GitHub, and from nothing else. If this
conversation wrote the change, or discussed how to write it, it is not the place to review it.
Start a new session given only the number and this guide, or, where that cannot be done, a fresh
subagent given the same. A fork of this conversation is not a clear context. Read the pull
request's description and the author's replies as claims to check, not as facts.

Then find where the review stands, from your own posts. Every round ends with a review signed
`_Reviewer agent_`, a clean one included (section 4), so the `commit_id` of your last one is the
commit you last reviewed, and its body ends with its verdict:

```bash
repo=ACCESS-NRI/access-config-utils; pr=<n>
gh api "repos/$repo/pulls/$pr/reviews?per_page=100" --jq \
    '[.[] | select(.body | contains("_Reviewer agent_"))] | last | {commit_id, submitted_at, body}'
for kind in issues pulls; do
  gh api "repos/$repo/$kind/$pr/comments?per_page=100" --jq '.[] | select(.user.type != "Bot")
      | "\(.created_at)  \(if (.body | contains("_Author agent_")) then "author"
        elif (.body | contains("_Reviewer agent_")) then "reviewer" else "person" end)
        \(.body | split("\n") | first)"'
done
gh api repos/$repo/pulls/$pr --jq .head.sha
```

The loop lists the comments on the pull request (`issues`) and in its threads (`pulls`), each
with who posted it, read off its signature, and leaves out the bots' (Codecov's, Read the Docs').

- **No review of yours**: review it (section 1).
- **Since your last review, the author has posted `ready for another look`**, after a round of
  fixes or bringing the branch up to date, **or a person has commented**, on the pull request or
  in a thread: review it again (section 6). Nothing else starts a round. Your own posts don't,
  and neither do the author's commits and thread replies before its `ready` comment, so that a
  round of fixes is read whole.
- **Your last review is at the head commit, with the verdict `no open finding`**, and no
  `OK to merge at <head sha>` of yours is posted: post it once the checks have passed
  (section 7).
- Otherwise there is nothing to do yet.

## 1. Read the pull request

```bash
gh api repos/$repo/pulls/$pr --jq '{title, body, base: .base.ref, sha: .head.sha, mergeable_state}'
gh api "repos/$repo/pulls/$pr/files?per_page=100" \
    --jq '.[] | "\(.status) \(.filename) +\(.additions) -\(.deletions)"'
base=$(gh api repos/$repo/pulls/$pr --jq .base.ref)
git fetch origin "$base" "+pull/$pr/head:pr-$pr"
[ -d ../pr-$pr ] || git worktree add --detach ../pr-$pr pr-$pr
git -C ../pr-$pr checkout --detach pr-$pr
```

Note the head commit: the review and any OK name it. Before running anything in the worktree,
install it in an environment of its own (`pip install -e ".[devel,test]"`):
`python -c "import access.config as a; print(a.__file__)"` has to name a file under `../pr-$pr`,
since an editable install of another checkout tests that checkout's code. Read the whole diff
(`git diff origin/$base...pr-$pr`), and the issue it closes, if any. Then read the code around the
diff: a change is judged by what it touches, not only by what it says.

## 2. Choose the checks from the changed files

Take the checks from the files the pull request changes, and nothing more. A test run the change
cannot affect costs time and proves nothing: a pull request that changes only `conda/` needs no
unit test. One that touches several rows gets all of them:

| Changed | Calls for |
|---|---|
| `src/access/config/` | the tests; for each module `<m>` changed, `tests/test_<m>.py` alone taking it to 100% (the command in `skills/check/SKILL.md`)\*; a binding check of the new tests: break a line they cover, see them fail, restore it and clear the bytecode\*; pre-commit |
| `entry_fragments.py`, `entry_render.py` | also `python -m pytest --doctest-modules src/access/config/ --no-cov`\* |
| `tests/conftest.py` | the tests, since every test file reads it; for each `tests/test_<m>.py` using what changed, that file alone taking `<m>` to 100%\* |
| `tests/test_<m>.py`, and no other file under `tests/` | that file alone taking `<m>` to 100%\*, the binding check of its new tests\*, pre-commit |
| a docstring, or `documentation/` | the strict documentation build; the examples of a changed page, run and compared with the output it shows\* |
| `conda/`, `setup.py`, `MANIFEST.in`, `LICENSE` | Conda build; the PyPA build and the import of its wheel; what the sdist and the wheel hold\* |
| `pyproject.toml` | by section: `[project]` and `[build-system]` as `conda/`; `[tool.ruff]`: pre-commit; `[tool.pytest]` and `[tool.coverage]`: the tests |
| `.pre-commit-config.yaml` | pre-commit |
| `.github/workflows/` | a reading of it, and a check that it parses\*. A job that runs on pull requests is tested by the pull request's own run; one that runs only at a push, a tag or a schedule is judged by reading it |
| `AGENTS.md`, `README.md`, `skills/`, the template | every name, count, command and link they state, checked against the code\*. `README.md` is also the description on PyPI |
| `scripts/` | pre-commit, and a run of the script where it can run\* |

CI runs what is not starred. At every pull request it runs the tests on Python 3.11 to 3.15 with
coverage, pre-commit, the PyPA build and the import of its wheel, and the strict documentation
build. Conda build runs at the pull requests that the Commands section of `AGENTS.md` lists. Where
one of those has passed at the head commit, its result stands for it: read it rather than running
it again. Run the starred ones yourself, in the worktree, and the others only where CI has not
run them.

```bash
sha=$(git rev-parse pr-$pr)
gh api "repos/$repo/commits/$sha/check-runs?per_page=100" \
    --jq '.check_runs[] | "\(.conclusion // .status)  \(.name)"'
gh api repos/$repo/commits/$sha/status --jq '.statuses[] | "\(.state)  \(.context)"'
```

Where a check CI runs has not finished, review without it, but don't post an OK before it passes.

## 3. What to look for

- **Correctness first**: an input that gives a wrong result, a crash, or a file that no longer
  round-trips byte for byte.
- **The rules of `AGENTS.md`** for the half the change touches: its invariants, the direction of
  the imports, the test conventions, and 100% coverage of each module from its own test file.
- **The documentation follows the code**: grep `src/` and `documentation/docs/pages` for each
  name the change touches, and read what they say about it.
- **Tests that bind**: a test that would pass with the code broken checks nothing.
- **Simplicity and scope**: code no line of the request needs, and changes beyond it.
- **The description**: each box ticked was run, and what it claims the change does, it does.

Post only what you can back. Each finding names an input and the wrong result it gives, or the
rule of `AGENTS.md` it breaks, with what you ran to see it. Open each with its weight:

- `Important:` a bug, or a broken rule. It blocks the OK.
- `Question:` something you could not settle. It blocks the OK until it is answered.
- `Nit (optional):` an improvement. It does not block.

A suspicion you could not confirm is a question, not a finding.

## 4. Post the review

Post one review a round, with the event `COMMENT`. GitHub refuses an approval or a request for
changes from the login that opened the pull request, which is usually the one you post as, and
the verdict is in the text. Its body names the commit reviewed, what you ran and with what result,
and ends with the verdict, `Verdict: changes needed.` or `Verdict: no open finding.`, just above
`_Reviewer agent_`. Each finding on a line the diff shows is an inline comment, and one on any
other line goes in the body, as `path:line`.

```bash
cat > review.json <<'EOF'
{
  "commit_id": "<head sha>",
  "event": "COMMENT",
  "body": "<summary>\n\nVerdict: changes needed.\n\n_Reviewer agent_",
  "comments": [
    {"path": "src/access/config/x.py", "line": 42, "side": "RIGHT",
     "body": "Important: <finding>\n\n_Reviewer agent_"}
  ]
}
EOF
gh api repos/$repo/pulls/$pr/reviews --input review.json
```

A comment's `line` is a line of the file at that commit, within a hunk of the diff, and GitHub
answers 422 where it is not. Never push to the pull request's branch: the fix is the author's.
A fix of a line or two can be offered as a `suggestion` block in the comment.

A clean round is posted as a review too, with no comment and the verdict `no open finding`, so
that section 0 can tell where the review stands. The OK follows, once the checks pass (section 7).

## 5. Watch for the replies

Subscribe to the pull request's activity: in Claude Code on the web, `subscribe_pr_activity`. Only
one session receives a pull request's events, and the author's usually holds them. Where the tool
says so, check back on a schedule instead, every 20 to 30 minutes, by running this guide again
(`/loop 30m /review-pr <n>` in Claude Code): section 0 picks up where the review stands. Wait
for the author's `ready for another look` comment, a person's comment, or the checks of a clean
round to finish. Keep watching until the pull request is merged or closed, or the user says
stop.

## 6. Review again

Read only what changed since the commit you last reviewed:

```bash
git fetch origin "$base" "+pull/$pr/head:pr-$pr"
git -C ../pr-$pr checkout --detach pr-$pr
git range-diff origin/$base <last reviewed sha> pr-$pr
```

`range-diff` pairs each commit of the branch with the one it was before, and leaves merge commits
out, so it shows the author's increment however the branch was brought up to date: by new
commits on top, by rewriting them, or by merging the base in.

- **Check each reply.** Read the code a `Fixed in <sha>` points to, and run the check that found
  the problem again. Weigh a disagreement on its evidence: where it holds, say so and resolve the
  thread, and where it does not, answer it in the thread.
- **Resolve each thread you opened once it is settled**, and leave the threads a person opened:
  they are the user's to settle. A thread is yours where its first comment is signed
  `_Reviewer agent_`. Where GraphQL is refused, as in Claude Code on the web, list the open
  threads and your comments, and resolve each of yours by its first comment, one call per thread,
  with the owner, repository, number and id written out:

  ```bash
  gh api repos/$repo/pulls/$pr/ccr/review_threads \
      --jq '.[] | select(.resolved | not) | .comment_ids[0]'
  gh api "repos/$repo/pulls/$pr/comments?per_page=100" \
      --jq '.[] | select(.body | contains("_Reviewer agent_")) | .id'
  gh api -X POST repos/ACCESS-NRI/access-config-utils/pulls/<n>/ccr/comments/<id>/resolve
  ```

  Elsewhere, GraphQL's `reviewThreads` lists them, with their authors, and `resolveReviewThread`
  resolves one.
- **Run the checks the increment's files call for** (section 2).
- **Post the round's review**, as in section 4: the increment's new findings, or none, with its
  verdict.

## 7. OK to merge

Post the OK once all of these hold at the head commit:

- no `Important:` or `Question:` is left open, and every thread you opened is resolved. Name in
  the OK any thread a person opened that is still open: GitHub merges only once it is resolved;
- every required check has passed, and every other check has passed or was skipped by a
  condition of its own, as a job is that runs only when certain files change;
- the branch is as the repository's git workflow requires before a merge
  ([`skills/git-workflow/SKILL.md`](../git-workflow/SKILL.md)), up to date with its base where it
  asks for that. If it is not, ask the author to bring it up to date first, since that makes a
  new head.

```bash
gh api repos/$repo/issues/$pr/comments -F body=@ok.md
```

`ok.md` reads `OK to merge at <full head sha>.`, then what the last round checked and ran, then
`_Reviewer agent_`. The OK holds for that commit only. Keep watching: what is pushed after it is
reviewed again once the author posts `ready for another look` (section 6). Where the branch was
only brought up to date, and `range-diff` shows no change to the author's commits, only the
checks remain, and then post a new OK. Merging is not yours: the author merges, once its user
tells it to.
