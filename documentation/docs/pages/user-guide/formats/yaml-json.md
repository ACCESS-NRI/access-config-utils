# YAML and JSON

YAML and JSON already have libraries that read and write them. Their parsers therefore wrap those
libraries, and do not have a grammar of their own: [ruamel.yaml](https://yaml.dev/doc/ruamel.yaml/)
for YAML, and the `json` module of the standard library for JSON. They have the same `parse` and
`str` as the other parsers. The configuration they return, however, is the library's own data. When
you edit it, the rules of the library apply, and not those that [Editing](../editing.md) describes:

- nested mappings and lists are the library's types, not `Config` and `ConfigList`;
- nothing checks the type of a value: any value the library can write can be assigned;
- lists can have any length, and keys any name.

## YAML

`YAMLParser` reads YAML files, such as the `config.yaml` of a Payu experiment. The configuration is
a `YAMLConfig`. This is the round-trip mapping of ruamel.yaml, a `CommentedMap`, and its nested
mappings and lists are `CommentedMap` and `CommentedSeq` objects. As an example, we use this file:

```yaml title="config.yaml"
# PBS configuration
queue: normal
walltime: 03:00:00
jobname: 1deg_jra55_ryf

model: access-om2
submodels:
  - name: atmosphere
    model: yatm
    ncpus: 1

  - name: ocean
    model: mom
    ncpus: 216

collate:
  enable: true
  restart: true
```

Save it as `config.yaml` in the current directory, or adapt the path to where your file is. We parse
it, change three values and print the result:

```python
from pathlib import Path

from access.config import YAMLParser

config = YAMLParser().parse(Path("config.yaml").read_text())
config["walltime"] = "05:00:00"
config["submodels"][1]["ncpus"] = 240
config["collate"]["mpi"] = False
print(str(config))
```

This prints:

```text
# PBS configuration
queue: normal
walltime: 05:00:00
jobname: 1deg_jra55_ryf

model: access-om2
submodels:
  - name: atmosphere
    model: yatm
    ncpus: 1

  - name: ocean
    model: mom
    ncpus: 240

collate:
  enable: true
  restart: true
  mpi: false
```

ruamel.yaml keeps the comments, the order of the keys and the quotes of every string. However, it
does not keep the layout of the file. It writes the whole file with one indentation, and it spells
some values in its own way: `True` as `true`, `null` as nothing, and `[ 1, 2 ]` as `[1, 2]`. `str`
therefore does not return what ruamel.yaml writes, but edits the text that was parsed. A
configuration that has not changed is written back exactly as it was read, unless a representer is
registered with ruamel.yaml after its first `str`, which rewrites the lines that representer
changes. After an edit, only the lines that changed are replaced in the text. The other lines keep
their indentation, spacing and spelling, even in a file that mixes several indentations. As a second
example, we use such a file:

```yaml title="mixed.yaml"
sync:
    enable: False   # set to true to sync
    path: null
manifest:
  reproduce:
    exe: True
base_date: [ 1900, 1, 1 ]
```

Save it as `mixed.yaml` in the current directory too. We parse it, add a key to the innermost
mapping and print the result:

```python
config = YAMLParser().parse(Path("mixed.yaml").read_text())
config["manifest"]["reproduce"]["input"] = True
print(str(config))
```

This prints:

```text
sync:
    enable: False   # set to true to sync
    path: null
manifest:
  reproduce:
    exe: True
    input: true
base_date: [ 1900, 1, 1 ]
```

Only the new line differs from the file. It is indented like the lines around it, but it is written
in ruamel.yaml's spelling: `true`, next to the `True` of the line above. When the text can be edited
like this, lines that are added or changed use the line ending of the file, `\n`, `\r\n` or `\r`, and
a file without a final newline still has none after an edit.

ruamel.yaml writes some lines that differ in the file in the same way, such as `- True` and
`- true`. When two edits are near such lines, or one of them is added or removed, `str` cannot
always tell which of them changed. It can then rewrite or remove one that did not change, but the
data is still right.

Before `str` returns the edited text, it reads the text again and compares it with the
configuration. Sometimes the text does not read as the same data, or a changed line cannot be placed
in it. In that case, ruamel.yaml writes the whole file instead, with the indentation that the parser
detects from the file. This happens, for example, when a list that is written in brackets over
several lines changes. It also happens when an entry changes in a list that is nested directly in a
list, written `- - a`. A file that is indented in the same way throughout, like `config.yaml` above,
then keeps its indentation. A file that mixes several indentations comes back with one of them. In
both cases, every value is spelled in ruamel.yaml's way.

A list or a mapping that is emptied in place, for example with `clear()`, is written as `[]` or `{}`
after its key, as an empty one assigned is. A comment on the key's line follows it. A comment before
its first entry is left out, and comes back once it has an entry again. ruamel.yaml would write
either comment first and the `[]` or `{}` at the start of the next line, where it does not read.

The whole file that ruamel.yaml writes is read again too, for a configuration that was built rather
than parsed as well, because it does not always read. For example, when the `yaml` attribute, the
ruamel.yaml instance a configuration is written with, is set to offset the dashes of a list so far
that a mapping in the list starts further in than its next key. `str` then raises the error of
reading it rather than return the text, and `save` leaves the file as it was.

ruamel.yaml does not write what stands before the `---` that starts the document, such as comments
and directives like `%YAML 1.2`, nor the `---` itself. `str` puts back those of the file in front of
what ruamel.yaml writes, as long as the text then still reads as the same data. Under a `%YAML 1.1`
directive, it may not: ruamel.yaml writes values for YAML 1.2, and YAML 1.1 reads some of them
differently, such as the string `yes`, which it reads as true. ruamel.yaml's text is then written
alone.

YAML does not allow a mapping to have the same key twice, and ruamel.yaml refuses such a file with a
`DuplicateKeyError`. Some files do repeat a key, however. For example, some diagnostic tables of
ACCESS-OM3 list a field twice. `YAMLParser` reads such a file when the key has the same value, of
the same type and with the same tag, each time, because every reader that accepts the file then
agrees on its value. A key with two different values still raises `DuplicateKeyError`, because
readers differ on which value it has: ruamel.yaml would keep the first, and PyYAML keeps the last.
`1`, `1.0` and `true` are three different values, and as keys they are three different keys, which
Python takes for one, so a mapping with two of them raises `DuplicateKeyError` too.

The repeated lines are written back as they are, also when you edit other keys. When you change or
delete a key that is repeated, the change is made where the key is first written, and every line
that repeats a key is removed, because it would give the key two values, or keep it. The comments
and blank lines around them stay. A key repeated inside braces, as in `{a: 1, b: 2, a: 1}`, shares
its line with other keys, which ruamel.yaml writes without the repeat, so an edit on that line
writes the whole file instead.

The top level of the file has to be a mapping. Anything else raises `TypeError`.

### Files of several documents

A YAML file can hold several documents, separated by `---`. The manifests of a Payu experiment are
such files: `manifests/exe.yaml`, for example, holds a header, then the executables of the
experiment and their hashes. `parse` and `load` refuse a file of several documents, with the
`ComposerError` of ruamel.yaml. `parse_all` and `load_all` read every document instead, and return
a `YAMLStream`: a tuple of the documents, in order. Each document is a `YAMLConfig`, which you edit
as described above. As an example, we use this manifest:

```yaml title="exe.yaml"
format: yamanifest
version: 1.0
---
work/atmosphere/um_hg3.exe:
  fullpath: /g/data/vk83/apps/um7/bin/um_hg3.exe
  hashes:
    binhash: b5bababbeff372c0424d3daf017e54f4
    md5: 4b355376dcfd736cb165b84595a25099
work/ocean/mom5.x:
  fullpath: /g/data/vk83/apps/mom5/bin/mom5.x
  hashes:
    binhash: 8a3e5d0c1f9b7e2d4c6a8f0b2d4e6c8a
    md5: 2c4e6a8b0d2f4a6c8e0b2d4f6a8c0e2b
```

Save it as `exe.yaml` in the current directory. We load it, read the header, change the hash of a
file and print the result:

```python
stream = YAMLParser().load_all("exe.yaml")
print(len(stream), stream[0]["format"])
stream[1]["work/ocean/mom5.x"]["hashes"]["md5"] = "6d1b9f3e5a7c9e1b3d5f7a9c1e3b5d7f"
print(str(stream))
```

This prints:

```text
2 yamanifest
format: yamanifest
version: 1.0
---
work/atmosphere/um_hg3.exe:
  fullpath: /g/data/vk83/apps/um7/bin/um_hg3.exe
  hashes:
    binhash: b5bababbeff372c0424d3daf017e54f4
    md5: 4b355376dcfd736cb165b84595a25099
work/ocean/mom5.x:
  fullpath: /g/data/vk83/apps/mom5/bin/mom5.x
  hashes:
    binhash: 8a3e5d0c1f9b7e2d4c6a8f0b2d4e6c8a
    md5: 6d1b9f3e5a7c9e1b3d5f7a9c1e3b5d7f
```

Each document is read from its own part of the file, as `parse` reads a file that holds it alone. A
part ends at the end of the line with the `...` that ends its document, if there is one, and
otherwise where the next document starts. What sits between two documents, such as comments, `...`
and directives like `%YAML 1.2`, is in the part of one of them, and is written back with it. `str`
writes the text of each document in turn, so only the lines that changed differ from the file, and
`save` writes that text to a file, as the `save` of a configuration does. When ruamel.yaml has to
write a document whole, it writes the `---` and the `...` that the document has in the file too, so
the documents stay apart, and `str` puts back what stands before the `---`, as it does for a file of
one document. You can edit the documents, but you cannot add, remove or reorder them, because what
separates two documents is in the text of one of them.

Every document has to be a mapping, and a file with no document, or with an empty document, raises
`TypeError`. ruamel.yaml reports an error in the syntax at its line in the file. An error in the
content of a document, such as a key written twice with two values, is reported at its line in the
part of the document, counted from the start of the part.

## JSON

`JSONParser` reads JSON files, such as the `forcing.json` of an ACCESS-OM2 configuration. The
configuration is a `JSONConfig`, which is a `dict` that holds the data as `json` reads it. Nested
objects are `dict`s and arrays are `list`s, and you edit them directly.

JSON has no comments, and its whitespace has no meaning. A file is therefore its data, plus the way
the data is formatted. As long as the data does not change, `str` gives back the text as it was
read. After an edit, the text is written again from the data, with the formatting of the file. A
file written by a program, with one set of `json.dumps` options throughout, is written with those
options, and an edit changes exactly the lines that `json.dumps` writes differently. A file
formatted by hand is written in the closest style that can be detected from it. Each of its lists
keeps its own formatting, on one line or with one element on each line. As an example, we use this
file:

```json title="run.json"
{
    "name": "run",
    "levels": [1, 2, 3],
    "files": [
        "a.nc",
        "b.nc"
    ]
}
```

Save it as `run.json`. We parse it, add a key, and append an element to each list:

```python
from access.config import JSONParser

config = JSONParser().parse(Path("run.json").read_text())
config["dt"] = 900
config["levels"].append(4)
config["files"].append("c.nc")
print(str(config))
```

This prints:

```text
{
    "name": "run",
    "levels": [1, 2, 3, 4],
    "files": [
        "a.nc",
        "b.nc",
        "c.nc"
    ],
    "dt": 900
}
```

The configuration is plain data, so a value that JSON cannot hold is only found when the text is
written. A tuple, a set or a key that is not a string makes `str` raise `TypeError`, with a message
that says where the value is. For example, with a tuple:

```python
config["shape"] = (360, 300)
try:
    str(config)
except TypeError as error:
    print(error)
```

This prints:

```text
tuple at ['shape'] cannot be written as JSON
```

Invalid JSON raises `json.JSONDecodeError`, from the standard library. This includes a trailing
comma after the last element of an object or an array, which some readers accept. A file whose top
level is not an object raises `ValueError`.
