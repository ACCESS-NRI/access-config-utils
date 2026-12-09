# MOM6 parameter files

`MOM6InputParser` reads the parameter files of the MOM6 ocean model, such as the `MOM_input` of an
ACCESS-OM3 configuration, and `MOM6OverrideParser` reads its `MOM_override`. The format is
described in [MOM6's
documentation](https://mom6.readthedocs.io/en/main/Runtime_Parameter_System.html#mom6-parameter-file-syntax).
You create the parser like this:

```python
from access.config import MOM6InputParser

parser = MOM6InputParser()
```

## How a parameter file reads

A parameter file is a list of assignments, one on each line, and the configuration is a dict of
them. A parameter block, which opens with `NAME%` and closes with `%NAME`, is a nested dict. As an
example, we use this file:

```text title="MOM_input"
DT = 1800.0                     !   [s]
                                ! The (baroclinic) dynamics time step.
FRAZIL = True                   !   [Boolean] default = False
KPP%
N_SMOOTH = 3                    ! default = 0
MATCH_TECHNIQUE = "MatchGradient" ! default = "SimpleShapes"
%KPP
```

Save it as `MOM_input` in the current directory, or adapt the path to where your file is. We parse
it and print two parameters and the block:

```python
from pathlib import Path

config = parser.parse(Path("MOM_input").read_text())
print(config["DT"], config["FRAZIL"], dict(config["KPP"]))
```

This prints:

```text
1800.0 True {'N_SMOOTH': 3, 'MATCH_TECHNIQUE': 'MatchGradient'}
```

Keys are case-sensitive, as they are for MOM6. Comments start with `!`, and are kept wherever they
are. This includes the lines of documentation that MOM6 writes under each parameter of the files it
produces. C-style comments are read as MOM6 reads them. After a parameter, `/*` makes the rest of
the line a comment. On a line of its own, the comment runs to the end of the first line that holds
`*/`, so it can span several lines:

```text
/* Settings for the
   generic tracers */
 USE_generic_tracer = True
```

As this example shows, a line may also start with blanks, which MOM6 ignores.

A `!` comment on a line of its own opens a C-style comment too, at its first `/*`, unless a `*/`
follows it on that line. MOM6 reads it that way, so here `DT_THERM` is not read:

```text
! Disabled: /* breaks restarts
DT_THERM = 3600.0
*/
```

A `!` comment after a parameter opens none. A C-style comment that no `*/` closes, of either kind,
is refused, as MOM6 stops on it. That includes a `/*` in a file name, as in `! Inputs: INPUT/*.nc`.

A line that is not a parameter, a block's first or last line or a comment is kept as it is, and
gives no key. MOM6 skips such a line with a warning, because it names no parameter. A Fortran
namelist group, for example, is read as its parameters, which MOM6 takes like any others:

```text
&MOM_memory_nml
    SYMMETRIC_MEMORY = True
/
```

MOM6 stops on such a line if it names a parameter that MOM6 reads, as `DT_THERM 3600.0` does with
its `=` left out. The parser cannot know which parameters those are, so it reads that line as
nothing. A line that MOM6 reads in another way, or always stops on, is refused. That is a line
holding, before any comment, `=`, `%`, `define`, `undef`, `#override` followed by a blank, `//`
or a quote that is not closed, and a line ending in `&` or `\`, which MOM6 joins to the next line.

## Values

| Written | Read as |
|---|---|
| `3` | `int` |
| `1800.0`, `1.0E-03` | `float` |
| `"MatchGradient"`, `'abc'` | `str` |
| `MatchGradient`, `mosaic` | `str`, a string written without quotes |
| `True`, `False` | `bool` |
| `48, 40` | a list |

A parameter cannot be written without a value, so assigning `None` raises `UnsupportedEntryError`.
So does a string that contains both quote characters, because MOM6 has no way of escaping a quote. A
new string is written in the quotes of the string it replaces, or of the nearest string above it. A
new parameter that is a string is always written with quotes.

A word without quotes is a string, as it is for MOM6. It starts with a letter or an underscore,
and the rest is letters, digits, underscores, dots and `*`: a file name such as `ocean_hgrid.nc` is
one, and so is the coordinate mode `Z*`. A spelling of a logical is not a string, because MOM6
reads `true`, `F` or `T.` as a logical when the parameter is one: such a value is not read, unless
it is `True` or `False`. An unquoted string can only be changed to another word that could be
written without quotes. By default, assigning any other string, such as `"two words"`, `"true"` or
`"a-b"`, raises `TypeError`.

## Editing

A new parameter of a block is written after the last parameter of that block. A dict assigned to a
new key is written as a new block, after the last line of the file. Here we do both:

```python
config["KPP"]["ENHANCE_DIFFUSION"] = False
config["CVMIX_DDIFF"] = {"USE_CVMIX_DDIFF": True, "STRAT_RATIO_DDIFF": 2.55}
print(str(config))
```

This prints:

```text
DT = 1800.0                     !   [s]
                                ! The (baroclinic) dynamics time step.
FRAZIL = True                   !   [Boolean] default = False
KPP%
N_SMOOTH = 3                    ! default = 0
MATCH_TECHNIQUE = "MatchGradient" ! default = "SimpleShapes"
ENHANCE_DIFFUSION = False
%KPP
CVMIX_DDIFF%
USE_CVMIX_DDIFF = True
STRAT_RATIO_DDIFF = 2.55
%CVMIX_DDIFF
```

Deleting a parameter deletes the comment on its line. It does not delete the lines of documentation
below it, which are comments of their own. A parameter written twice is read as the last value it is
given, as MOM6 reads it, and deleting it deletes both lines. Where one of those lines opens with
`#override`, MOM6 reads that one instead, as [Override files](#override-files) explains.

## Override files

A line may open with `#override`, which gives the parameter a value that wins over what any other
line gives it. A `MOM_override` file is made of such lines. The key is the name of the parameter:

```python
print(dict(parser.parse("#override MINIMUM_DEPTH = 4.5 !None\n")))
```

This prints:

```text
{'MINIMUM_DEPTH': 4.5}
```

Changing the value or the name of the parameter keeps the directive, and deleting the parameter
deletes the whole line. A new parameter is written as a copy of the nearest parameter of its kind
above it, a single value or a list, so it opens with `#override` if that one does. Where there is
none to copy, `MOM6InputParser` writes a line without the directive. That happens in a
`MOM_override` that holds only comments, and to a new list in one that holds only single values.
MOM6 stops when that line and the one in `MOM_input` give the parameter different values. So for a
`MOM_override`, use `MOM6OverrideParser`. It reads what `MOM6InputParser` reads, but writes
`#override` where there is nothing to copy:

```python
from access.config import MOM6OverrideParser

override = MOM6OverrideParser().parse("! Overrides of MOM_input\n")
override["DT"] = 900.0
print(str(override))
```

This prints:

```text
! Overrides of MOM_input
#override DT = 900.0
```

A parameter given twice in one file is read as its last line, and an assignment changes that line.
MOM6 takes the line that opens with `#override` instead, wherever it is. Where that line comes
first, the value read here is not the one MOM6 uses, and an assignment does not reach the model.

## What is not read

- `#define` and `#undef`, with or without `#override` before them, and `#override` before the line
  that opens or closes a block.
- C++-style comments, which start with `//`.
- Blocks nested in blocks, a logical spelled in lower case (`true`) or as a letter (`T`), and an
  unquoted string that starts with anything other than a letter or an underscore, or holds any
  character other than letters, digits, underscores, dots and `*`: a `-`, a `:` or a `/`, for
  example.
