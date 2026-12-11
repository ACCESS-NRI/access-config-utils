# Contributing

Contributions are welcome, as issues and pull requests on
[GitHub](https://github.com/ACCESS-NRI/access-config-utils). If you plan a significant change,
please discuss it in an issue before you open a pull request.

## Development installation

Work in a virtual environment, with the package installed in editable mode together with its
development and test dependencies:

```bash
git clone https://github.com/ACCESS-NRI/access-config-utils.git
cd access-config-utils
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[devel,test]"
pre-commit install
```

## Tests

Run the tests with:

```bash
python -m pytest
```

Coverage is measured on every run, and reported in the terminal and in `htmlcov/`. It is 100% of the
lines of `src/access/config`, and a change has to keep it there, error paths included. While you
work on one module, it is much faster to run its tests alone:

```bash
python -m pytest tests/test_parallel_layouts.py -q --no-cov
```

Finish with a full run all the same. The grammars share `config.lark`, and the constraints share
their interfaces, so a change in one module often breaks the tests of another.

### One test file per module

`tests/` mirrors `src/`: there is a `tests/test_<module>.py` for each module, and each test file
takes its module to 100% coverage **on its own**. This is stricter than the total that the ordinary
report shows, so check it for the module that you changed:

```bash
m=config_store
python -m pytest tests/test_$m.py -o addopts="" --cov=access.config.$m \
       --cov-report=term-missing --cov-fail-under=100
```

Two files are exceptions, because something has to show that the pieces still fit together.
`test_parser.py` drives the whole parser stack through `parse` and the mapping interface, and
`test_parallel_layouts.py` runs real searches of real component trees. Together with the tests of
the format modules, they show that real files still round-trip byte for byte.

### Fakes and mocks

The tests of a module replace what it imports from *other modules of the package*, and nothing else:

- Lark's `Tree`, `Token`, `Lark` and `Reconstructor` are always the real classes. Building a
  `Tree("key_value", [...])` to hand to a function is building its input, not mocking it. This is
  how the awkward branches are reached.
- Mocks use `unittest.mock`, not pytest's `monkeypatch`: `patch.object`, and `patch.multiple` for
  several collaborators at once.
- Patch the module that imports a name, and not the one that defines it. Every import in the package
  is `from access.config.X import name`, so each importer has its own reference to the name.
- A fixture whose fakes depend on arguments that are only known later enters its patches on a
  `contextlib.ExitStack` that it holds. A `with patch(...)` inside the function it returns would
  unwind at once.
- `Mock(spec=SomeDataclass)` sees methods and properties, but not the fields declared without a
  default, which are only annotations. Use a `MagicMock` instead, and assign what the code reads.

`tests/conftest.py` holds what more than one file needs. These are the hand-written stateful fakes
`FakeStore` and `FakeContext`, builders of tree nodes, the compiled grammars of the parsers of the
package, and the tables of the text that each parser writes for a new entry.

### Checking that a test can fail

Coverage says that a line ran, not that a test would notice if it changed. To check that a test
binds, break the code that it covers and see that test fail. Then clear the bytecode:

```bash
find . -name __pycache__ -type d -not -path "./.git/*" | xargs rm -rf
```

Python checks a `.pyc` file against the size and modification time of its source. An edit of the
same length that is undone within the same second therefore leaves the broken code loaded.

### Doctests

The `Examples:` sections of the `parallel_*` modules are doctests, which
`tests/test_parallel_doctests.py` runs with the tests. Those of the other modules are not run by it.
After changing one, run them all:

```bash
python -m pytest --doctest-modules src/access/config/ --no-cov
```

## Code style

The code is checked and formatted with [ruff](https://docs.astral.sh/ruff/), through the pre-commit
hooks. After `pre-commit install`, they run on every commit. Lines of code have up to 120
characters, and docstrings and comments up to 92. The complexity check, `C901`, is enforced: split a
function instead of silencing the check. Every source file starts with the same two-line Apache-2.0
header, and every new module with `from __future__ import annotations`. Everything is annotated,
tests included (`-> None`).

## Docstrings

The docstrings follow the Google style, and the [API reference](../api/index.md) is generated from
them by [mkdocstrings](https://mkdocstrings.github.io/):

- The sections are `Args:`, `Returns:`, `Yields:`, `Raises:` and `Examples:`, in that order, each
  after a blank line, with their entries indented one level and their continuations two.
- Types are repeated in the docstring, spelled as the annotation spells them:
  `name (Type): Description.` under `Args:`, `Type: Description.` under `Returns:` and `Yields:`,
  and `ExceptionType: When.` under `Raises:`.
- A constructor's arguments, dataclass fields included, are documented on the class, never on
  `__init__`. An attribute that is not an argument gets a `#` comment where it is defined.
- How much to write depends on where it is. The public API, the `parallel_*` modules and every
  module docstring get all the sections. A function internal to the parser half keeps its summary,
  its explanation, `Raises:` and `Examples:`, and leaves out `Args:`, `Returns:` and `Yields:`. A
  private helper gets a summary and at most two more lines. The reasons for a design are written
  once, in the module docstring or in a comment beside the code they explain.
- The markup is reStructuredText's inline markup: double backticks for code, `*emphasis*` for a
  parameter's name, `**bold**` for emphasis, and no Sphinx roles.
- The text is rendered as Markdown. A list is therefore preceded by a blank line. A block of code is
  indented and introduced with a single colon, never `::`. A list of terms is a bullet list, `-
  **term**: definition`, never a reStructuredText definition list.

The documentation is built in strict mode. A docstring that mkdocstrings cannot read, such as an
argument documented under a name that the function does not have, therefore fails the build.

## Documentation

This site is built with [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/) from the
ACCESS-NRI documentation template,
[documentation-infra](https://github.com/ACCESS-NRI/documentation-infra). It is published on Read
the Docs, which is configured by `.readthedocs.yaml`. Everything else is in `documentation/`:

- `mkdocs.yml`, the configuration, including the navigation;
- `docs/pages/`, the pages, one Markdown file each, the API reference in `docs/pages/api/`;
- `abbreviations.md`, the glossary behind the tooltips of abbreviations;
- `requirements.txt`, the packages the build needs;
- `lychee_config.toml`, the configuration of the link check.

The rest of `documentation/` is kept as the template has it, so that it can be updated from there:
`hooks/`, `overrides/`, the stylesheets, scripts, fonts and logos under `docs/`, `requirements.txt`
and `.readthedocs.yaml`.

Each page of the API reference is a run of `::: access.config.<module>` blocks, with one page for
each concept. A new module needs a block on the right page, and a row in the table of the [API
reference](../api/index.md). A new page needs an entry in the `nav` of `mkdocs.yml`, otherwise the
strict build fails.

To preview the site while you edit it, install the requirements in an environment of their own, and
serve the site:

```bash
pip install -r documentation/requirements.txt
mkdocs serve -f documentation/mkdocs.yml
```

The continuous integration builds the site with warnings treated as errors. To check this before you
push, run the same build:

```bash
READTHEDOCS_CANONICAL_URL=https://access-config-utils.readthedocs.io/latest/ \
    mkdocs build --strict -f documentation/mkdocs.yml
```

The variable stands in for the one that Read the Docs sets, without which the build refuses to run.
The date at the foot of each page comes from its git history, so a page that has not been committed
makes the strict build warn.

The examples on the pages are meant to be run: the output shown after each one is what it printed.
Read the Docs builds a preview of the site for every pull request, and links to it in a comment on
the pull request. The `Check links` workflow checks the links of the preview, with
the configuration in `lychee_config.toml`.

## Comparing with f90nml

`scripts/run_f90nml_tests.py` runs the test suite of
[f90nml](https://github.com/marshallward/f90nml), a widely used namelist parser, with its readers
replaced by `FortranNMLParser`. It reports where the two read a file differently. It runs the suite
twice, as it is and with the readers replaced, and only blames the difference on this parser. Each
failure is sorted by its cause. A failure can be a file that cannot be read, values that are read
differently, or a file that one parser refuses and the other does not. It can also be a test of the
writer or the API of f90nml, which is not a test of reading. The script is a diagnostic and not a
test, so it exits with 0 unless it cannot run:

```bash
pip download f90nml --no-binary :all: --no-deps
tar xzf f90nml-*.tar.gz
python scripts/run_f90nml_tests.py --source f90nml-<version>
```

`-v` lists the tests and files in each group, and `--json PATH` also writes the full report to a
file.

## Before committing

Run these from the root of the repository, and stop at the first one that fails:

```bash
ruff format .
ruff check .
python -m pytest
```

`pre-commit run --all-files` runs the formatting checks that the continuous integration runs. After
changing a docstring or a page, also build the documentation in strict mode, as described above.
`AGENTS.md`, the README, the task guides in `skills/` and these pages state names, counts and rules.
If your change affects one of them, update them in the same change, because nothing checks them.

## Branches

From release 1.0.0 on, the project follows
[OneFlow](https://www.endoflineblog.com/oneflow-a-git-branching-model-and-workflow), a git workflow
with one long-lived branch, `main`. Every other branch lasts only as long as the work it holds, and
is then merged back and deleted. There are four kinds of them:

- A feature branch holds one change, such as a new feature, a bug fix or an improvement to the
  documentation. It starts from `main`, and is merged back into `main` through a pull request. Its
  name is free, except that the prefixes `release/`, `hotfix/` and `merge-back-` are reserved for
  the other three kinds.
- A release branch prepares a release, and is named after its version, such as `release/1.0.0`. It
  starts from the commit of `main` that the release is made from.
- A hotfix branch fixes a release that is already published, and is named after the version it
  makes, such as `hotfix/1.0.1`. It starts from the tag of the release it fixes.
- A merge-back branch merges a published release or hotfix back, and is named after its version,
  such as `merge-back-1.0.0`. It starts from the release or hotfix branch once its tag is pushed, as
  [Releases](#releases) describes.

New features keep being merged into `main` while a release is prepared. A pull request with a fix
that the release needs is therefore opened against its release branch, rather than against `main`.
The fix reaches `main` when the release branch is merged back.

## Pull requests

The history of `main` is semi-linear, apart from the merge-back branches, as [Releases](#releases)
describes. This means that each pull request is merged with a merge commit of its own, but its
branch is rebased onto the tip of `main` first and holds no merge commit itself. GitHub merges a
pull request only once its branch is up to date with `main`. The `Enforce Semi-Linear History`
workflow also fails a pull request whose branch contains a merge commit.

To bring your branch up to date, rebase it onto `main` and push it again:

```bash
git fetch origin
git rebase -S origin/main
git push --force-with-lease --force-if-includes
```

`main` takes only signed commits, and a rebase makes new ones: `-S` signs them, unless
`commit.gpgsign` already does. `--force-if-includes`, from git 2.30, refuses the push when the
branch on GitHub holds a commit that yours never included, such as a suggestion committed during
the review, rather than overwriting it. A pull request into a release branch is brought up to date
in the same way, with the release branch in place of `main`.

Don't use the "Update branch" button of the pull request to merge `main` into a feature branch. By
default it adds a merge commit, which the workflow refuses.

## Releases

A release is published by pushing a tag that starts with `v`, such as `v1.0.0`. The `CD` workflow
then publishes the package on [PyPI](https://pypi.org/project/access-config-utils/) and on the
[accessnri conda channel](https://anaconda.org/accessnri/access-config-utils), and Read the Docs
builds the documentation of the new version. The version of the package is read from the tag by
[setuptools-scm](https://setuptools-scm.readthedocs.io/), so no commit sets it.

The version follows [Semantic Versioning](https://semver.org/) from release 1.0.0 on. It is written
with all three of its numbers, MAJOR.MINOR.MICRO, even where the last is 0: the tag is `v1.0.0`,
never `v1.0` as `v0.7` was. A release that breaks code using the public API raises MAJOR. One that
adds to the public API raises MINOR, and one that only fixes bugs, as a hotfix does, raises MICRO.
The public API is the names that `access.config` exports, imported from there, as [What to import
from where](../api/index.md#what-to-import-from-where) lists them. Any other import path can change
in any release, and so can the modules under Internals in the API reference. That leaves out
`AllocationStrategy`, the base class of the allocation modes, which `access.config` does not
export, and the grammar contract that a new parser imports from `access.config.grammar_contract`.

From release 1.0.0 on, every release is prepared on a release branch. The releases up to 0.7.1 were
tagged on `main` directly. Before you start a release, check that the last weekly run of the
`Conda build` workflow on `main` passed. GitHub tells only the person who last changed the
workflow's schedule when that run fails. Otherwise, a failure shows first at the push of the release
branch, where it holds back the tag. Anyone with write access to the repository can create a release
branch. To start a release, create its branch from `main`, or from an earlier commit of `main`, and
push it:

```bash
git fetch origin
git switch -c release/1.0.0 origin/main
git push -u origin release/1.0.0
```

The fixes that the release needs are then merged into the release branch through pull requests, as
[Branches](#branches) describes. Nobody can push to a release branch directly, as
[Rulesets](#rulesets) describes. The `CI` workflow runs at every push to a release or hotfix branch,
and for every pull request into one, as it does for `main`. For a push, GitHub reads these triggers
from the pushed commit. A branch that starts from a commit made before they were added, such as
`v0.7.1`, is therefore tested only through its pull requests. The `Conda build` workflow, which
lints and builds the conda recipe, runs at every push to a release or hotfix branch too, and for
every pull request into one. Otherwise, it builds the recipe only for a pull request into `main`
that changes `conda/`, `pyproject.toml`, `setup.py`, `LICENSE`, `MANIFEST.in` or the workflow, once
a week on `main`, and when it is run by hand. It also builds the recipe where the `Recipe changed`
job, which looks for these files, fails.

Once the release is ready, and the `CI` and `Conda build` workflows pass on the tip of the release
branch, tag the commit they passed on with the version. Then push the tag to publish the release.
Only a repository admin can push it, as [Rulesets](#rulesets) describes. In this example, replace
`<commit>` with the hash of that commit:

```bash
git fetch origin
git tag v1.0.0 <commit>
git push origin v1.0.0
```

Publishing a release on GitHub, with a new tag whose target is that commit, does the same.

Then merge the release back into `main`. Don't open a pull request from the release branch itself.
Bringing it up to date with `main`, or resolving a conflict with it, would add commits to the
release branch after its tag. Instead, create a merge-back branch from the release branch, and push
it:

```bash
git fetch origin
git switch -c merge-back-1.0.0 origin/release/1.0.0
git push -u origin merge-back-1.0.0
```

Then open a pull request from the merge-back branch into `main`. The pull request is merged with a
merge commit, and the merge-back branch is never rebased. This keeps the tagged commit in the
history of `main`. Otherwise, setuptools-scm would work out the version of the later commits of
`main` from an earlier tag. The merge-back branch holds the merge commits of the fixes merged into
the release branch. The `Enforce Semi-Linear History` workflow therefore passes a pull request from
a branch of this repository that merges a release's tag back without checking it. That is a branch
whose name gives the version of a tag it holds, such as `merge-back-1.0.0` holding `v1.0.0`, and
whose base does not hold that tag yet.

GitHub merges the pull request only once the merge-back branch is up to date with `main`, which it
stops being as soon as a feature is merged into `main`. Bring it up to date by merging `main` into
it, and resolve any conflict in that merge. You can use the "Update branch" button of the pull
request, with its default of a merge commit, or a signed merge, `git merge -S origin/main`, on the
merge-back branch. `main` is never merged into the release branch itself.

Once the pull request is merged, a repository admin deletes the release branch. A release branch
that holds no commit of its own has nothing to merge back, since its tag is already on a commit of
`main`: it is only deleted.

### Hotfixes

Anyone with write access can create a hotfix branch too. To fix a published release, create one from
its tag, and push it:

```bash
git fetch origin --tags
git switch -c hotfix/1.0.1 v1.0.0
git push -u origin hotfix/1.0.1
```

The fix is merged into the hotfix branch through a pull request, as a fix for a release is, and is
reviewed there. Once the `CI` and `Conda build` workflows pass on the tip of the hotfix branch, tag
that commit with the new version, `v1.0.1`, and push the tag, as for a release. The hotfix is then
merged back into `main` through a merge-back branch created from the hotfix branch, such as
`merge-back-1.0.1`, as a release is. A repository admin then deletes the hotfix branch.

Where a release branch is being prepared at that time, the hotfix is merged back into the release
branch instead, so that the coming release includes the fix too. The fix reaches `main` when the
release is merged back. Open the pull request of the merge-back branch against the release branch.
GitHub merges it only once the merge-back branch is up to date with the release branch, so merge the
release branch into the merge-back branch first, never into the hotfix branch. Never merge `main`
into the merge-back branch then, since that would put unreleased features into the release.

### Rulesets

A ruleset is a set of rules that GitHub enforces on the branches or tags whose names match it. The
people a ruleset lists can bypass it, which means that its rules don't apply to them. Besides the
ruleset of `main`, five rulesets in the settings of the repository protect the release and hotfix
branches and the tags of the releases:

- **release and hotfix history**: nobody can force-push a release or hotfix branch, which would drop
  a tagged commit from its history, and the branch takes only signed commits.
- **release and hotfix changes**: a release or hotfix branch changes only through a pull request,
  merged with a merge commit. The pull request merges only once its branch is up to date, every
  review thread is resolved, and it has passed the checks that `main` requires and the `Conda Build`
  job. These checks are copied by hand from the ruleset of `main`, so a check added to, renamed in
  or removed from the workflows is changed in both rulesets. Nothing restricts creating a branch:
  the ruleset has no "Restrict creations" rule, and "Do not require status checks on creation" is
  ticked, since two of its checks, `check-semi-linear` and `check-links / check-build-status`, come
  only from pull requests. Anyone with write access can therefore create a release or hotfix branch.
- **release and hotfix deletion**: only a repository admin can delete a release or hotfix branch.
- **release tags**: nobody can move or delete a tag that starts with `v`. To remove one pushed by
  mistake, an admin first sets the enforcement of this ruleset to Disabled, which turns its rules
  off. PyPI never takes the same version twice, so the version of such a tag cannot be published
  again anyway.
- **release tag creation**: only a repository admin can create a tag that starts with `v`, and so
  publish a release.

Repository admins can bypass the third and the fifth, so pushing a tag and deleting a branch merged
back are theirs. Nobody can bypass the other three. Every other change to a release or hotfix branch
goes through a pull request, an admin's included.
