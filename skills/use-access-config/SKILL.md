---
name: use-access-config
description: Use the access-config-utils library (import access.config) from another project. Use when code has to read, edit or write a configuration file of an ACCESS model (Fortran namelist, MOM_input, nuopc.runconfig, nuopc.runseq, field_table, Rose rose-*.conf, Payu config.yaml, JSON), or to enumerate MPI/OpenMP layouts for a model with iter_layouts, as access-profiling does.
---

# Using access-config-utils

This is for code that *calls* the library. To change the library itself, read `AGENTS.md`.

Everything is imported from `access.config`. Do not import from its submodules.

```python
from access.config import (
    FortranNMLParser, MOM6InputParser, MOM6OverrideParser, NUOPCParser, NUOPCRunSeqParser,
    FieldTableParser, RoseConfParser, YAMLParser, JSONParser,
    UnsupportedEntryError,
)
```

## Configuration files

### Pick the parser from the file

| File | Parser | Keys |
|---|---|---|
| `input.nml`, `ice_in`, any Fortran namelist | `FortranNMLParser` | any case; held in upper case |
| `MOM_input` | `MOM6InputParser` | exact |
| `MOM_override` | `MOM6OverrideParser` | exact |
| `nuopc.runconfig` | `NUOPCParser` | exact |
| `nuopc.runseq` | `NUOPCRunSeqParser` | exact |
| `field_table` (legacy format) | `FieldTableParser` | any case; held in lower case |
| `rose-suite.conf`, `rose-app.conf` | `RoseConfParser` | exact; `!` marks are part of the key |
| `config.yaml`, any YAML | `YAMLParser` | exact |
| payu `manifests/*.yaml`, any YAML of several documents | `YAMLParser`, with `load_all` | exact |
| any JSON | `JSONParser` | exact |

There is no detection by file name: choose the parser.

### Read, edit, write

```python
config = FortranNMLParser().load("input.nml")      # a str or a pathlib.Path
config["fms_nml"]["domains_stack_size"] = 8000000  # edit like a dict
config.save("input.nml")                           # the path is always given
```

`parse(text)` and `str(config)` do the same for a text already in memory. Files are read and
written as UTF-8. A file that was not edited is written back byte for byte; an edit changes only
what it touches, and comments, spacing and line endings stay. `save` replaces a file whole or not
at all (a new file beside it, with its mode, moved over it; a link is followed, or with
`follow_symlinks=False` replaced itself; `atomic=True` refuses rather than write over a file in
place where no new file can be made beside it), and does not write a file that already holds the
text. A parse error from `load` carries a note naming the file.

The result is a `dict`: a `Config` for the grammar parsers (a block is a nested `Config`, a list
a `ConfigList`), a `YAMLConfig` or a `JSONConfig` for the other two. Read with `[]`, `.get`, `in`.
A key written without a value reads as `None`; in a Fortran namelist, a null (`x =`, a skipped
position, a bare `n*`) instead keeps what an earlier assignment in the group wrote, and an edit
writes to that assignment.

A YAML file of several documents, such as a payu manifest (a header, `---`, then the files and
their hashes), is refused by `load` and read by `load_all` (`parse_all` for a text): a
`YAMLStream`, which is a tuple of one `YAMLConfig` per document, in order. Edit the documents;
`str` and `save` write the whole file, changed only where you edited it.

```python
header, files = stream = YAMLParser().load_all("manifests/input.yaml")
files["work/INPUT/grid.nc"]["hashes"]["md5"] = new_md5
stream.save("manifests/input.yaml")
```

Two shapes to expect:

- A Fortran group written twice is a list of blocks (`ConfigBlockList`), not one block.
- A field table method is a list of read-only records: replace one whole,
  `rows[1] = {**rows[1], "itable": 45}`.
- The dict holds a key's entries together. `cfg.file_order()` gives the file's order instead, one
  `(key, index)` per entry: records of one method with other methods between them come apart, each
  with its index in the list.

### What an edit may do

| Edit | How | If refused |
|---|---|---|
| Change a value, same type | `cfg[key] = value` | `TypeError` for another type; `UnsupportedEntryError` for text that would read back as something else there, such as `Path("1e+05")` in a nuopc.runconfig |
| Change a value's type, in place | make the parser with `type_changes="shape"` (scalar ↔ list, same type) or `"any"`, then assign | `TypeError` where the policy refuses it, or for a block or records; `ValueError` for a key assigned twice, or written with qualifiers, skipped positions, a repeat count or over several lines |
| Change a list, any length | assign, `append`, slices, `del` | `ValueError` under two elements, or for a namelist list written with repeat counts, qualifiers or several assignments |
| Add a key, a list, a block | `cfg[new] = value`, `cfg[new] = {...}` | `ValueError` for an unusable name, `UnsupportedEntryError` for a value the format cannot write |
| Give a valueless key a value | `cfg[key] = value` | `TypeError` for a list or a dict; `ValueError` if the file assigns the key more than once; `UnsupportedEntryError` if the value cannot be written into its line |
| Rename a key or a block in place | `cfg.rename(old, new)` | `KeyError` if missing, `ValueError` if taken or unusable |
| Delete | `del cfg[key]`, `pop` | `KeyError` |
| Replace an existing block | not possible: edit its entries, or delete and assign | `SyntaxError` |

`UnsupportedEntryError` is a `TypeError`. A failed edit changes nothing. Types are exact: `1.0` is
not `1`, and every Rose value is a `str` (`"4"`, not `4`). The one exception: an `int` given for a
`float`, or to a list of floats, is written and held as a `float` (`900` over `1800.0` is `900.0`). A subclass of a builtin counts as the
builtin, so a value read by `YAMLParser` (a ruamel.yaml `ScalarFloat`, a quoted `str`, an anchored
`ScalarBoolean`) can be assigned as it is. A file the format does not allow
raises `lark.exceptions.UnexpectedInput` from `parse` and `load`.

YAML and JSON are edited as the plain mappings they are, with none of these restrictions.

### Rose: ignored settings

`!KEY` (ignored by the user) and `!!KEY` (by a program) are keys of their own, so `"KEY" in section`
is false for an ignored setting. `RoseConfParser` returns a `RoseConfig`, for the file and for each
section, with methods that take the name with or without marks:

```python
conf = RoseConfParser().load("rose-suite.conf")
settings = conf["jinja2:suite.rc"]
settings.active()                       # what Rose uses: {name: value}, ignored ones left out
settings.enable("MAIN_IOS_NPROC", "4")  # drop the marks in place; set or add the value
settings.ignore("MAIN_IOS_NPROC", "!!") # mark it in place; "!" by default
conf.enable("namelist:nlsizes")         # sections work the same way
```

## Layout search

```python
from access.config import (
    Domain, ParallelComponent, CoreSharing, iter_layouts,
    RootAllocation, FixedAllocation, FreeAllocation, WeightedAllocation,
    MaxWastedCoreFractionConstraint, SubdomainAspectRatioConstraint,
)

model = ParallelComponent(
    "model",
    subcomponents=(
        ParallelComponent("atm", domain=Domain((192, 144))),
        ParallelComponent("ocn", domain=Domain((360, 300))),
    ),
    local_constraints=(MaxWastedCoreFractionConstraint(max_fraction=0.05),),
)
allocations = RootAllocation(
    subcomponents={
        "atm": FixedAllocation(48),
        "ocn": FreeAllocation(local_constraints=(SubdomainAspectRatioConstraint(max_ratio=2.0),)),
    },
)
for layout in iter_layouts(model, 104, allocations=allocations):
    ocean = layout.find("ocn")
    print(ocean.n_cores, ocean.n_ranks, ocean.threads_per_rank, ocean.decomposition.grid.shape)
```

- **Two trees.** `ParallelComponent` says what the model is (names, domains, constraints that always
  hold). `RootAllocation(subcomponents={name: ...})` says how cores are divided for this study, keyed
  by component name. A component the allocations leave out gets a default.
- **Modes.** `FixedAllocation(n)` or `(core_fraction=)`, `FreeAllocation(min_cores=, max_cores=,
  min_core_fraction=, max_core_fraction=, core_step=)`, `WeightedAllocation(weight)`. Threads come from
  `thread_range=(low, high)` on any allocation, inherited from the root, whose default is `(1, 1)`.
- **Constraints.** A `LocalConstraint` judges one component and goes in its `local_constraints`
  (`MaxWastedCoreFractionConstraint` goes on the parent whose idle cores it bounds); a
  `GroupConstraint` (`RankRatioGroupConstraint`, `EqualCoresGroupConstraint`) judges siblings and goes
  in the **parent's** `group_constraints`, naming them by component name. Both kinds can be given on
  the component or on its allocation. The ready-made ones are all exported from `access.config`.
- **Shared cores.** `core_sharing=CoreSharing.SHARED` on a parent makes its sub-components run in turn
  on one range, each from its own `core_offset` (ESMF's `rootpe`), as NUOPC components do.
- **The search is lazy.** Layout counts reach millions: iterate, use `itertools.islice`, and never
  call `list()` on a production-sized search. Narrow it with allocations first, constraints second.
- **Reading a layout.** `layout.find(name)` finds a component at any depth (`KeyError` if absent).
  A leaf has `n_cores`, `n_ranks`, `threads_per_rank` and `decomposition` (`None` without a domain);
  a parent has `sub_layouts`, `threads_per_rank is None`, and `idle_cores`.
- **Storing a layout.** `layout.to_dict()` is JSON-safe; `ComponentLayout.from_dict(data)` rebuilds
  and validates it.
- **No layouts found.** The search yields nothing and says why only in the log. Turn it on:

  ```python
  import logging

  logging.basicConfig()
  for name in ("access.config.parallel_layouts", "access.config.parallel_allocation_strategies"):
      logging.getLogger(name).setLevel(logging.DEBUG)
  ```

  Bad arguments raise `ValueError` or `TypeError`, most at the call and a few at the first `next()`
  (`AttributeError` for a `RootAllocation` below the root, under a parent that divides its cores).

The full documentation is at <https://access-config-utils.readthedocs.io/>.
