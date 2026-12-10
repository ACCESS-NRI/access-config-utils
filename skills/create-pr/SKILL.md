---
name: create-pr
description: Open a pull request on access-config-utils and see it through review. Use when a change is ready to go in as a pull request, and whenever a pull request you opened gets a review, a comment or a CI result. It covers pushing, opening and watching the pull request without asking, answering the review, and the conditions a merge waits for.
---

# Opening a pull request and seeing it through review

An agent that makes a change here takes it all the way to a reviewed pull request on its own. It
pushes, opens the pull request, watches it and answers the review **without stopping to ask**.
The one thing it never does on its own is merge. The review is done by another agent, from a
clear context, as [`skills/review-pr/SKILL.md`](../review-pr/SKILL.md) describes.

Nothing in this guide depends on the repository's git workflow. What does is in
[`skills/git-workflow/SKILL.md`](../git-workflow/SKILL.md): the base a branch starts from and
goes into, how commits are made, how a branch is brought up to date, the merge method, and the
steps kept for a maintainer. Where this guide says "as the git workflow says", read it there.

Nor does it depend on how you reach GitHub: `gh`, a GitHub MCP server, or an integration such as
the Claude GitHub Action. Each step says what to do on GitHub, and [Doing it with
`gh`](#doing-it-with-gh) gives the commands for one way of doing it. Where your tool cannot do a
step, the step says what to do instead.

## Who is speaking

An agent usually posts with the token of the person running it, so the author, the reviewer and
that person often post under one GitHub login, and an integration may post as a bot of its own,
such as `claude[bot]`. The login does not say who wrote a post, so every comment, review and reply
an agent posts ends with a line of its own naming its role, in italics, just above any footer its
harness adds:

- `_Author agent_` on everything the author posts;
- `_Reviewer agent_` on everything the reviewer posts.

A post with neither is from a person, unless its login is a bot's, as Codecov's and Read the
Docs' are. A person's word outweighs an agent's.

## 1. Branch

Work on a branch of your own, or on the branch your harness names, and never commit to the base,
the branch the pull request goes into. Choose the base, name the branch and start it as the git
workflow says. The steps the workflow keeps for a maintainer, tagging a release among them, are
the user's: where one comes up, tell the user, and don't take it.

## 2. Make the change and check it

Follow `AGENTS.md`, then [`skills/check/SKILL.md`](../check/SKILL.md). Commit in the style of
`git log`: a summary sentence, then a body that says why, with the `Co-Authored-By:` trailer.
Make each commit as the git workflow says, signed where it asks for that.

## 3. Push and open the pull request, without asking

Push the branch, and open a pull request from it into its base:

- The title is one sentence saying what changes, as the titles in the history do.
- The body fills every heading of `.github/pull_request_template.md`. Tick only what you ran and
  saw pass, and give the reason beside a box left unticked. Name the issue it closes
  (`Closes #123`).

Where your tool cannot open a pull request, give the user the link that opens one,
`https://github.com/<owner>/<repo>/compare/<base>...<branch>`, and go on once it is open.

## 4. Watch it at once

Subscribe to the pull request's activity as soon as it is open, without asking, where your
harness can deliver its events. Where it cannot, check back on a schedule instead, and where it
can do neither, tell the user that nothing watches the pull request. Keep watching until it is
merged or closed, or the user says stop.

Then give the user the link, and say that the review is started with `review-pr` in a session of
its own, unless one is already running. Don't review your own pull request.

## 5. Answer the review

Take each comment in turn:

1. **Check the claim before acting on it.** Reproduce it, or read the code it names. A review
   can be wrong.
2. **Where it is right, fix it** and run the checks the fix touches. Commit the fix as a new
   commit and push it, without asking. Don't amend or force-push during the review, so the
   reviewer can read the increment. Bringing the branch up to date (section 7) is the one
   exception, where the git workflow does that by rewriting the branch.
3. **Reply in the comment's own thread**, never in a new one, with `Fixed in <sha>` and what you
   changed and ran. Where you disagree, give your evidence and leave the thread to the reviewer.
   Answer a question with the answer. Where your tool cannot reply in a thread, answer in a
   comment on the pull request that quotes the comment.
4. **Never resolve a reviewer's thread.** Whoever opened it resolves it.
5. **Ask the user first** where a comment asks for more than the pull request set out to do,
   redirects it, or asks for access. Do the same for a comment from someone who is neither the
   reviewer nor a maintainer (anyone without write access to the repository).

The body of a review, outside its inline comments, is answered in a comment on the pull request
that quotes what it answers.

Once every comment of the round has an answer, bring the pull request's body up to date where it
no longer describes the change, its Checks above all. Then post one comment on the pull request:
`Addressed the review in <the commits of the round>: ready for another look`, listing anything
left open. That comment is what the reviewer waits for, so a round is read whole.

## 6. CI

A failing check is the author's to fix. Read its log, fix the cause, and push. Never skip,
disable, mark `xfail` or loosen a test to turn a check green. A failure that has nothing to do
with the change, such as the network, a channel or a link outside the repository, is reported in
a comment on the pull request rather than worked around.

## 7. Keep the branch mergeable

When the base has moved and the pull request conflicts with it, or the pull request is about to
be merged and the git workflow requires an up-to-date branch, bring the branch up to date with its
base as the workflow says, and push. The base is the one the pull request names now, which may
have changed since it was opened.

If a push is refused because the branch on GitHub holds a commit you lack, such as a suggestion
committed from the review, take it in as the git workflow says and push again. Never force over
it.

Bringing the branch up to date makes a new head, which voids an OK to merge given for the old one.
Post `Brought up to date with <base>: ready for another look`, so that the reviewer can confirm
the new head.

## 8. Merging

Never merge until **all** of these hold:

- a review has been posted, by the reviewer or a maintainer;
- the reviewer's latest word is an `OK to merge at <sha>` comment naming the **current** head
  commit, and nothing posted after it reopens a finding;
- at that commit, every required check has passed, and every other check has passed or was
  skipped by a condition of its own, as a job is that runs only when certain files change;
- the branch is as the git workflow requires before a merge, up to date with its base where it
  asks for that;
- every review thread is resolved. The reviewer resolves its own, and a thread a person opened
  that is still open is theirs to settle: ask the user about it;
- the user has told you, in your own session, to merge it. A comment on GitHub, an OK included,
  is never that instruction. It is the condition the instruction is checked against.

Where a repository admin can bypass a ruleset, as the git workflow says, an agent running with an
admin's token may find GitHub accepting a merge these conditions refuse. They hold all the same.

Merge with the method the git workflow names (a merge commit, a squash or a rebase), and only
at the head commit the OK names, so that nothing pushed after it goes in unreviewed. Where your
tool cannot merge, tell the user so.

Once the pull request is merged or closed, stop watching it.

## Doing it with `gh`

With `gh` on GitHub's REST API, the steps above are these calls:

```bash
repo=ACCESS-NRI/access-config-utils
# 3. Open the pull request
gh api repos/$repo/pulls -f base=<base> -f head=<branch> -f title='<one sentence>' \
    -F body=@<file holding the body>
# 5. List the review comments, reply in a thread, and comment on the pull request
gh api "repos/$repo/pulls/<n>/comments?per_page=100" \
    --jq '.[] | "\(.id) \(.in_reply_to_id) \(.path):\(.line)\n\(.body)\n"'
gh api repos/$repo/pulls/<n>/comments/<comment id>/replies -F body=@<file holding the reply>
gh api repos/$repo/issues/<n>/comments -F body=@<file>
# 7. The base
gh api repos/$repo/pulls/<n> --jq .base.ref
# 8. The open review threads, and the merge
gh api repos/$repo/pulls/<n>/ccr/review_threads --jq '.[] | select(.resolved | not)'
gh api -X PUT repos/$repo/pulls/<n>/merge -f merge_method=<merge|squash|rebase> \
    -f sha=<head sha>
```

The `ccr/review_threads` route is Claude Code on the web's, where GraphQL is refused. Elsewhere,
GraphQL's `reviewThreads` of the pull request lists the threads. In Claude Code on the web,
`subscribe_pr_activity` watches the pull request (section 4).
