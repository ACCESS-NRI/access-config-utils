# Reading and writing

Every format has its own parser, which you import from `access.config`:

| Format | Parser |
|---|---|
| [Fortran namelists](formats/fortran-namelists.md) | `FortranNMLParser` |
| [MOM6 parameter files](formats/mom6.md) | `MOM6InputParser`, `MOM6OverrideParser` |
| [NUOPC run configurations](formats/nuopc-runconfig.md) | `NUOPCParser` |
| [NUOPC run sequences](formats/nuopc-runseq.md) | `NUOPCRunSeqParser` |
| [FMS field tables](formats/field-tables.md) | `FieldTableParser` |
| [Rose configurations](formats/rose.md) | `RoseConfParser` |
| [YAML](formats/yaml-json.md) | `YAMLParser` |
| [JSON](formats/yaml-json.md#json) | `JSONParser` |

All the parsers work in the same way. `load` reads a file and returns the configuration it holds,
and `save` writes the configuration to a file. `parse` and `str` do the same for a text that you
already have: `parse` takes the text of a file, and `str` turns the configuration back into text.
Here we look at what the parsers that
are built on a grammar have in common. That is all of them except the YAML and JSON parsers, which
wrap a library of their own. [YAML and JSON](formats/yaml-json.md) describes how those two differ.

## Parsing

As an example, we use the first parameters of the `MOM_input` of an ACCESS-OM3 configuration,
together with one of its parameter blocks. The comments are MOM6's documentation of each parameter:

```text title="MOM_input"
! === module MOM ===
DIABATIC_FIRST = True           !   [Boolean] default = False
                                ! If true, apply diabatic and thermodynamic processes, including buoyancy
                                ! forcing and mass gain or loss, before stepping the dynamics forward.
DT = 1800.0                     !   [s]
                                ! The (baroclinic) dynamics time step.
DT_THERM = 3600.0               !   [s] default = 1800.0
                                ! The thermodynamic and tracer advection time step.
KPP%
N_SMOOTH = 3                    ! default = 0
                                ! The number of times the 1-1-4-1-1 Laplacian filter is applied on OBL depth.
MATCH_TECHNIQUE = "MatchGradient" ! default = "SimpleShapes"
%KPP
```

Save it as `MOM_input` in the current directory, or adapt the path in the examples to where your
file is. `load` takes the path of the file, as a `str` or a `pathlib.Path`:

```python
from access.config import MOM6InputParser

config = MOM6InputParser().load("MOM_input")
print(config["DT"], config["DIABATIC_FIRST"], config["KPP"]["MATCH_TECHNIQUE"])
```

`parse` takes the text of the file, and not its path. `MOM6InputParser().parse(text)` gives the same
configuration for the text that `load` reads.

This prints:

```text
1800.0 True MatchGradient
```

The configuration is a `Config`, which is a `dict`. A block of entries, such as MOM6's `KPP%` block
here, is a nested `Config`. You can use everything that a dict offers:

```python
print(isinstance(config, dict), list(config))
print(len(config["KPP"]), "N_SMOOTH" in config["KPP"], config.get("DTBT", "not set"))
```

The output is what a dict would give:

```text
True ['DIABATIC_FIRST', 'DT', 'DT_THERM', 'KPP']
2 True not set
```

The values are read as Python values: an `int`, a `float`, a `str` or a `bool`. A key written
without a value is read as `None`, unless an earlier assignment in a namelist gave it one, as
[Fortran namelists](formats/fortran-namelists.md#lists) describes. A Fortran namelist can also hold
a `complex`, and a NUOPC run configuration a `pathlib.Path`. A Rose configuration holds only
strings, because Rose gives a setting no type. A value written as a list is a `ConfigList`, which is
a `list`. The page of each format explains how its values are written and what they are read as.

## Keys

How the keys are matched depends on the format. Each parser does what the model that reads the file
does:

| Format | Keys |
|---|---|
| Fortran namelists | Matched in any case, and read in upper case: `config["fms_nml"]` is `config["FMS_NML"]` |
| FMS field tables | Matched in any case, and read in lower case |
| All the others | Matched exactly: `DT` and `dt` are two keys |

When you add a key to the configuration, it is written into the file exactly as you spelled it,
whatever case the dict holds it in.

## Writing

`str` gives the text of the configuration. As long as you have not changed anything, this is the
text that was parsed, byte for byte. We can check this:

```python
from pathlib import Path

text = Path("MOM_input").read_text()
print(str(MOM6InputParser().parse(text)) == text)
```

This prints:

```text
True
```

After an edit, `str` gives that text with the edit made, and nothing else changed. The comments, the
blank lines, the spacing and the way every other value is written are as they were.
[Editing](editing.md) describes what you can change.

The `str` of a block is the text of its body. For example, for the `KPP` block:

```python
print(str(config["KPP"]))
```

This prints:

```text
N_SMOOTH = 3                    ! default = 0
                                ! The number of times the 1-1-4-1-1 Laplacian filter is applied on OBL depth.
MATCH_TECHNIQUE = "MatchGradient" ! default = "SimpleShapes"
```

### Writing to a file

`save` writes the text of the configuration to a file. It always takes the path, because a
configuration does not remember the file it was read from. `load` and `save` read and write UTF-8,
whatever the locale, and leave the line endings of the file as they are, so a file with Windows line
endings is written back with them.

`save` replaces the file whole or not at all. It writes the text to a new file next to the
original, with the permissions of the original, makes sure it is on the disk, and then moves the new
file over it, so that a write that fails, on a full disk for instance, leaves the original as it was.
A file that already holds the text is not written at all, and keeps its modification time. A
symbolic link is followed, and the file it points to is replaced. With `follow_symlinks=False`, the
link itself is replaced by the new file instead, and the file it pointed to is left as it was: use it
for a configuration kept in a repository, so that the edit stays in the repository rather than
reaching a file outside it that others share. That works even when you may not write the file the
link points to, and the new file has its permissions, plus leave for you to read and write it. A
link that points to no file is replaced by a new file too, rather than followed to create one. Any
other file that you may not write is refused with `PermissionError`, as writing over it would be.
Because the file is replaced rather than written over, other hard links to it go on holding the old
text, and the new file belongs to whoever saves it. A path that is not a regular file, such as
`/dev/stdout`, and a file in a directory where you cannot create a file, are written over in place
instead, except that a link that is not followed is refused there. With `atomic=True`, such a file
is refused with `PermissionError` too, so that it is never written over in place, where a write that
fails would leave it cut short. Here we change the time step and write the file back:

```python
path = Path("MOM_input")
config = MOM6InputParser().load(path)
config["DT"] = 900.0
config.save(path)
print(path.read_text().splitlines()[4])
```

The last line prints the line of the file that we changed:

```text
DT = 900.0                     !   [s]
```

Only the value was rewritten. The spaces after it are therefore those of the file, and the comment
starts one column earlier than before.

## Malformed files

What happens when a file is not valid? A text that the format does not allow raises one of Lark's
`UnexpectedInput` exceptions, which says where the problem is. Here the string on the second line
is never closed:

```python
from lark.exceptions import UnexpectedInput

try:
    MOM6InputParser().parse('DT = 1800.0\nINPUTDIR = "INPUT\n')
except UnexpectedInput as error:
    print(type(error).__name__, "at line", error.line, "column", error.column)
```

This prints:

```text
UnexpectedCharacters at line 2 column 12
```

When `load` cannot parse a file, the exception it raises is the parser's own, with a note that
names the file. Python prints the note after the message, and the exception holds it in
`__notes__`:

```python
Path("broken_input").write_text('DT = 1800.0\nINPUTDIR = "INPUT\n')
try:
    MOM6InputParser().load("broken_input")
except UnexpectedInput as error:
    print(error.__notes__)
```

This prints:

```text
['while reading broken_input']
```

A parser only reads what its format allows. It refuses everything else, and does not guess. The page
of each format lists what it does not read.
