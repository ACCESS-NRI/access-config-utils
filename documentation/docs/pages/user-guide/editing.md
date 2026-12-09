# Editing

You edit a configuration as you would edit a dict: you assign to a key, delete a key, or change a
list in place. Each change is made to the text straight away, so `str` always gives the text of the
configuration as it is now. In the examples we edit the first group of the `ice_in` file that CICE
reads in an ACCESS-OM3 configuration:

```fortran title="ice_in"
&setup_nml
  conserv_check = .false.
  diagfreq = 960
  dumpfreq = "y"
  histfreq = "d", "m", "x", "x", "x"
  npt = 35040
/
```

Save it as `ice_in` in the current directory, or adapt the path in the examples to where your file
is. Everything described here is true for every parser that is built on a grammar. That is all of
them except the YAML and JSON parsers, which are described in [YAML and JSON](formats/yaml-json.md).

## Changing a value

When you assign to a key that the configuration already has, its value is rewritten, and nothing
else. Here we change three values:

```python
from pathlib import Path

from access.config import FortranNMLParser

config = FortranNMLParser().parse(Path("ice_in").read_text())
setup = config["setup_nml"]
setup["diagfreq"] = 480
setup["dumpfreq"] = "m"
setup["conserv_check"] = True
print(str(config))
```

This prints the whole file, with the three new values:

```text
&setup_nml
  conserv_check = .true.
  diagfreq = 480
  dumpfreq = "m"
  histfreq = "d", "m", "x", "x", "x"
  npt = 35040
/
```

A new value is written in the same notation as the one it replaces. A string keeps the same quotes,
unless the new string contains that quote character, in which case the other one is used. A logical
is spelled in the same way: `T` becomes `F`, and `.false.` becomes `.true.`. A real keeps the
notation of the one it replaces: its exponent letter, so a `d` stays a `d`, the number of digits in
its exponent, a `+` before it, and a point with no digits after it. Over `1.e-6`, `2e-6` is written
`2.e-6`, over `1.0D-06` it is `2.0D-06`, and over `1.0d0`, `2.5` is `2.5d0`. Only the notation is
copied: the digits are always the fewest that read back as the value. A real with no exponent stays
without one where Python writes it without one, and an exponent that Python adds is written without
padding, as `1e-6`.

The new value has to be of the same type as the old one. The type is checked exactly: a `float` is
not an `int`, a `bool` is not an `int`, and a NumPy integer is not a Python one. A value of another
type raises `TypeError`. There is one exception: a whole number given for a real is that real, so an
`int` assigned to a key that holds a `float` is written, and held, as a `float`. A time step of
`1800.0` given `900` becomes `900.0`. The other way round is refused, as we see when we try to
give an integer a `float`:

```python
try:
    setup["npt"] = 35040.0
except TypeError as error:
    print(error)
```

This prints:

```text
Trying to change value type
```

If you do want to give a key a value of another type, make the parser take it, with its
`type_changes` argument. The new value is then written where the old one was: the rest of the line
and its comment stay, and a value of the old one's type keeps its notation, such as its quotes. With `type_changes="shape"`, a scalar can become a list and a list a scalar, as long as the
values keep the one type that the old ones have. With `type_changes="any"`, a value of any type can
take the place of any other. The default, `"refuse"`, raises `TypeError` as above. Here we make a
scalar a list and a list a scalar:

```python
config = FortranNMLParser(type_changes="shape").parse(Path("ice_in").read_text())
setup = config["setup_nml"]
setup["dumpfreq"] = ["y", "m"]
setup["histfreq"] = "m"
print(str(config))
```

This prints:

```text
&setup_nml
  conserv_check = .false.
  diagfreq = 960
  dumpfreq = "y", "m"
  histfreq = "m"
  npt = 35040
/
```

Under `"shape"`, `setup["npt"] = "x"` still raises `TypeError`, because a string is not an integer.
Whatever the policy, an entry that says more than its values cannot change its type, because new
text would drop what it says: an entry assigned more than once, one written with array qualifiers,
skipped positions or a repeat count, and a list written over several lines, with the comments that
end them, raise `ValueError`. So does a list of fewer than two values, which is a scalar. A block and
a list of field table records never change their type, and raise `TypeError`. To give any of those a
value of another type, delete the key and assign it again. It is then written as a new entry, at the
end of its block.

A list that you hold stops standing for its key once the key holds a scalar: writing through it then
raises `TypeError`, as it would otherwise make the key a list again.

A value of a subclass of `bool`, `int`, `float` or `str` counts as that type, and is written and held
as it. The values ruamel.yaml reads are such subclasses: a float from a YAML file read by
`YAMLParser` is a `ScalarFloat`, a quoted string a `str` subclass, and an anchored boolean a
`ScalarBoolean`, which is taken for the `bool` it stands for. So a value read from a YAML file can be
assigned as it is.

## Lists

A value written as a list is a `ConfigList`. It is a `list`, so you can change it in all the usual
ways: by assigning an element or a slice, and with `del`, `append`, `extend`, `insert`, `pop`,
`remove`, `clear`, `sort`, `reverse`, `+=` and `*=`. Here we change one element, delete the last two
and insert a new one at the start:

```python
histfreq = setup["histfreq"]
histfreq[2] = "y"
del histfreq[3:]
histfreq.insert(0, "h")
print(histfreq)
print(str(config).splitlines()[4])
```

This prints the list, and then its line in the file:

```text
['h', 'd', 'm', 'y']
  histfreq = "h", "d", "m", "y"
```

The elements that stay keep their text, comments included. A new element is written like its
neighbours, on their line or on a line of its own. If the elements of the list all have the same
type, the new element has to have that type too, except that an `int` given to a list of `float`s is
written as a `float`. To see where a new element goes, we use a list that
is written with one element on each line:

```fortran title="history.nml"
&setup_nml
  histfreq = 'd',  ! daily
             'm'   ! monthly
/
```

Save it as `history.nml`, and append an element to the list:

```python
history = FortranNMLParser().parse(Path("history.nml").read_text())
history["setup_nml"]["histfreq"].append("y")
print(str(history))
```

This prints:

```text
&setup_nml
  histfreq = 'd',  ! daily
             'm',
             'y'   ! monthly
/
```

A comment after an element belongs to that element, and is removed with it. The comment after the
last element is different. It ends the whole entry and stays at its end, which is why `! monthly`
now follows the new element.

A copy of a `ConfigList`, such as `histfreq[:]` or `list(histfreq)`, is a plain `list`, and changing
it changes nothing in the file. The same is true of the copies that `copy.copy`, `copy.deepcopy` and
`pickle` make, of a list or of a whole configuration. `copy.copy` gives a plain `dict` or `list`
holding the same values. `copy.deepcopy` and `pickle` give plain dicts and lists all the way down.

### What a list cannot become

- A list keeps at least two elements, because a single value is a scalar. Removing elements so that
  fewer than two are left raises `ValueError`.
- A list cannot become a scalar, and a scalar cannot become a list, unless the parser was made to
  take a change of type, as [Changing a value](#changing-a-value) describes. Otherwise it raises
  `TypeError`.
- A list whose elements all have the same type keeps that type. Adding an element of another type
  raises `TypeError`. A list of mixed types, such as a Fortran derived type written as a list of its
  components, still accepts an element of any type.
- In a Fortran namelist, some lists can have their elements changed, but not their number: changing
  the length raises `ValueError`. These are the lists written with a repeat count (`3*1.0`), with
  array qualifiers (`x(2) = ...`), with skipped positions (`1, , 3`) or over several assignments.
  [Fortran namelists](formats/fortran-namelists.md#lists) explains why.

## Adding keys

When you assign to a key that the configuration does not have, an entry is added for it. Here we add
three entries to the group, and a whole new group:

```python
setup["dump_last"] = True
setup["histfreq_n"] = [1, 1, 1, 1]
setup["restart_dir"] = None
config["grid_nml"] = {"grid_type": "tripole", "ncat": 5}
print(str(config))
```

This prints:

```text
&setup_nml
  conserv_check = .true.
  diagfreq = 480
  dumpfreq = "m"
  histfreq = "h", "d", "m", "y"
  npt = 35040
  dump_last = .true.
  histfreq_n = 1, 1, 1, 1
  restart_dir =
/
&grid_nml
  grid_type = "tripole"
  ncat = 5
/
```

A new entry goes after the last entry of its block, or of the configuration, and never inside a
comment. The one exception is a Rose configuration, where nothing closes a section: a setting of no
section goes after the last setting above the first section, or it would be part of a section. A
new entry is written as a copy of the nearest entry of the same kind, with the spacing and
punctuation of that entry. Its value is written in the notation of the format, so a `bool` is a
Fortran logical here. The first entry of a kind has nothing to copy. It is written in the way that
the parser of the format declares, with the indentation of the entry above it.

You can add:

- a scalar: an `int`, a `float`, a `str`, a `bool`, or any other type that the format reads;
- a list of two or more values;
- `None`, in a format that can write a key without a value;
- a `dict`, which adds a block, such as a namelist group, and fills it;
- a list of dicts, which adds records, in an FMS field table.

A dict that the format cannot write as a block is written one level deeper, where it can be. In a
namelist group, for example, `{"a": 1}` under the key `t` is the derived type `t%a = 1`.

A new key is written as you spelled it, and it has to be a name that the format allows. Otherwise it
raises `ValueError`. For example, the name of a namelist variable cannot contain a space:

```python
try:
    setup["history file"] = "iceh"
except ValueError as error:
    print(error)
```

This prints:

```text
Not a valid configuration key: 'history file'
```

A value that the format has no way of writing raises `UnsupportedEntryError`, which is a subclass of
`TypeError`. Its message says which types of value the format writes. For example, a MOM6 parameter
file cannot hold a key without a value:

```python
from access.config import MOM6InputParser, UnsupportedEntryError

mom_input = MOM6InputParser().parse("DT = 1800.0\n")
try:
    mom_input["DT_THERM"] = None
except UnsupportedEntryError as error:
    print(error)
```

This prints:

```text
This format cannot store None as 'DT_THERM' here: there is no way to write a key_null in 'start' with this value (value types this format writes: ['bool', 'float', 'integer', 'mom6_word', 'string'])
```

You cannot replace an existing block by assigning a dict to it: this raises `SyntaxError`. Edit its
entries instead, or delete the block and assign it again.

## Deleting keys

`del`, `pop`, `popitem` and `clear` remove the entries that write a key, together with the comment
on the same line. A line another entry shares stays, comment and all: deleting `b` from the Fortran
`a = 1 b = 2 ! two` leaves `a = 1 ! two`. The entries either side stay apart, even where only the
commas ending the deleted one's nulls parted them: deleting `b` from `a = .true.,b = 1,,c = 2`
leaves `a = .true.,c = 2`. Here we delete two of the entries we added:

```python
del setup["histfreq_n"]
del setup["restart_dir"]
print(str(config["setup_nml"]))
```

This prints the body of the group:

```text
  conserv_check = .true.
  diagfreq = 480
  dumpfreq = "m"
  histfreq = "h", "d", "m", "y"
  npt = 35040
  dump_last = .true.
```

A comment on lines of its own is left where it is, because it may describe the entries around it and
not the one you deleted.

## Giving a value to a key that has none

A key written without a value is read as `None`, unless an earlier assignment in a namelist gave it
one, as [Fortran namelists](formats/fortran-namelists.md#lists) describes. When you assign a value to
it, the value is written into its line, which keeps its place, its indentation and its comment. For
example, in a namelist:

```python
blank = FortranNMLParser().parse("&grid_nml\n  grid_file =  ! set by the run script\n/\n")
blank["grid_nml"]["grid_file"] = "grid.nc"
print(str(blank))
```

This prints:

```text
&grid_nml
  grid_file = "grid.nc"  ! set by the run script
/
```

The reverse is a change of type: assigning `None` to a key that has a value raises `TypeError`, and
so does assigning a list to a key that has none. Delete the key and assign it again instead.

Two more cases are refused. A key without a value that the file assigns more than once raises
`ValueError`, because the line to write into is not one line. A line that the value cannot be
written into, such as one whose punctuation differs from what the format writes for a new key,
raises `UnsupportedEntryError`. That is a `TypeError`, but the `ValueError` is not, so catch both.

## Renaming keys

`rename` writes a new name over a key where it stands. The entry keeps its value, its comments and
its place in the file, and the dict keeps its order. Here we rename a variable of the group:

```python
setup.rename("dump_last", "dump_final")
print(list(setup)[-1], setup["dump_final"])
```

This prints:

```text
DUMP_FINAL True
```

A block is renamed in the same way, and keeps its contents. The new name is written into the file as
you spell it. `rename` raises `KeyError` when the configuration has no such key. It raises
`ValueError` when the new name is already a key, when it is not a name the format allows there, and
for an entry that is not written under a key of its own: a namelist array gathered from several
assignments (written with qualifiers, `x(2) = ...`, a shorter assignment over a longer one, or nulls
keeping earlier values), a derived type written one component per line (`a%b = ...`), or the records
of a field table.

## A failed edit changes nothing

Every value is checked before anything is written. An edit that raises therefore leaves the file as
it was, and also the list that was being edited. Here we try to replace two elements, and the second
one has the wrong type:

```python
try:
    histfreq[0:2] = ["a", 2]
except TypeError as error:
    print(error)
print(histfreq)
```

This prints the error, and then the list, which is unchanged:

```text
Trying to change value type
['h', 'd', 'm', 'y']
```

The first of the two elements could have been changed, but the second could not, so neither was.

Text is checked once more. A string or a `Path` written over another value is first written in a
copy of its line, which is parsed back, so that text which would read as something else there is
refused rather than written. That costs a parse of the line, which for a list is the line holding
the whole list: a few milliseconds for one value, and for a long list of strings about what reading
that line took when the file was parsed. Assigning such a list whole parses it once, where changing
its elements one at a time parses it once for each. Numbers, logicals and field table records are
not parsed back, because their text cannot read as anything else.

## What cannot be done

| Edit | Raises |
|---|---|
| Giving a value another type, a list in place of a scalar, or a scalar in place of a list; adding an element of another type to a list whose elements all have one type; unless the parser takes it (`type_changes`) | `TypeError` |
| Changing the type of a value assigned more than once, or written with qualifiers, skipped positions, a repeat count or over several lines; giving a scalar a list of fewer than two values | `ValueError` |
| Writing through a list held from before its key became a scalar | `TypeError` |
| Assigning `None` to a key that has a value, or a list to a key that has none | `TypeError` |
| Giving a value to a key without a value that the file assigns more than once | `ValueError` |
| Giving a value to a key without a value whose line it cannot be written into | `UnsupportedEntryError` |
| Renaming a key to a name that is taken, or that the format does not allow there; renaming an array gathered from several assignments, a derived type written one component per line, or field table records | `ValueError` |
| Leaving a list with fewer than two elements | `ValueError` |
| Changing the length of a namelist list written with a repeat count, qualifiers, skipped positions or several assignments | `ValueError` |
| Giving one of the elements a repeat count stands for a value of its own | `ValueError` |
| Writing a position of a namelist array that no entry writes | `ValueError` |
| Adding a key the format does not allow as a name | `ValueError` |
| Adding a value the format cannot write, such as `None` in a MOM6 parameter file, an infinite or NaN `float`, or a string holding both quote characters in a format with no way of escaping them | `UnsupportedEntryError` |
| Writing a string of several lines in a Rose configuration, other than the value already there | `UnsupportedEntryError` |
| Writing a value over another whose text reads back as something else there, such as `Path("1e+05")`, which a nuopc.runconfig reads as a number | `UnsupportedEntryError` |
| Assigning a dict to a block that exists | `SyntaxError` |
| Changing a field of a field table record, rather than replacing the record | `TypeError` |

The page of each format adds what is particular to it.
