# access-config-utils

![CI](https://github.com/ACCESS-NRI/access-config-utils/actions/workflows/ci.yml/badge.svg) [![codecov](https://codecov.io/github/ACCESS-NRI/access-config-utils/graph/badge.svg?token=KtmrCtSyMv)](https://codecov.io/github/ACCESS-NRI/access-config-utils) [![License](https://img.shields.io/badge/license-Apache%202.0-blue?style=flat-square)](https://opensource.org/license/apache-2-0) [![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## About

access-config-utils is a Python package for working with the configurations of the climate models developed at
[ACCESS-NRI](https://github.com/ACCESS-NRI). It has two parts, which you can use independently of each other: parsers
for configuration files, and a search for parallelisation layouts.

## Key Features

Parsers:
- Various parsers for configuration files used across ACCESS-NRI models:
  - Fortran namelists (`FortranNMLParser`)
  - MOM6 parameter files, `MOM_input` (`MOM6InputParser`) and `MOM_override` (`MOM6OverrideParser`)
  - NUOPC run configurations, `nuopc.runconfig` (`NUOPCParser`)
  - NUOPC run sequences, `nuopc.runseq` (`NUOPCRunSeqParser`)
  - FMS field tables in the legacy format, `field_table` (`FieldTableParser`)
  - Rose configurations, `rose-suite.conf` and `rose-app.conf` (`RoseConfParser`)
  - YAML (`YAMLParser`) and JSON (`JSONParser`)
- Support for round-trip parsing, preserving comments and formatting
- Simple API

Parallelisation layouts:
- Enumeration of the layouts that a model can run on a number of cores. A layout gives the cores, the MPI ranks, the
  OpenMP threads and the process grid of each component, and the search is filtered by allocation strategies and
  constraints (`iter_layouts`)

## Documentation

The documentation is at [access-config-utils.readthedocs.io](https://access-config-utils.readthedocs.io/). It has a user
guide, which explains how each format is read, edited and written, and how to describe a model and search for its
parallelisation layouts. It also has a developer guide and an API reference.

## Installation

### Using pip

You can install the latest release directly from PyPI:
```shell
pip install access-config-utils
```

### From source

If you prefer to install from source:
```shell
git clone https://github.com/ACCESS-NRI/access-config-utils.git
cd access-config-utils
pip install .
```

## Usage

### Configuration files parsers

Here is a simple example of how to parse a text and modify its contents.

To read a file, call the `load` method of the appropriate parser. Edit the configuration like a Python dict, and
write it back with `save`:
```python
from access.config import FortranNMLParser

config = FortranNMLParser().load("input.nml")
config["fms_nml"]["domains_stack_size"] = 8000000
config.save("input.nml")
```

To parse a text that you already have, call the `parse` method instead:
```python
from access.config import FortranNMLParser

text = '''&data_nml
parameterA = 1
parameterB = 'abc'
/'''

config = FortranNMLParser().parse(text)
print(config)
```

This prints:

```text
&data_nml
parameterA = 1
parameterB = 'abc'
/
```

You can then modify the parsed content like a Python dict. Everything that you do not touch is reproduced exactly,
including the comments, the blank lines and the spacing:
```python
config["data_nml"]["parameterA"] = 2
print(config)
```

This prints:

```text
&data_nml
parameterA = 2
parameterB = 'abc'
/
```

You can also add new keys. They are written like the entries around them, with the same spacing, delimiters, quotes and
line endings. Each value is written in the notation of the format, so a `bool` becomes a Fortran logical here:
```python
config["data_nml"]["parameterC"] = True
config["data_nml"]["parameterD"] = [1, 2, 3]
config["new_nml"] = {"parameterE": "def"}
print(config)
```

This prints:

```text
&data_nml
parameterA = 2
parameterB = 'abc'
parameterC = .true.
parameterD = 1, 2, 3
/
&new_nml
parameterE = "def"
/
```

A value that the format cannot express raises `UnsupportedEntryError`. The file would otherwise no longer mean what the
dict says. Examples are `None` in a format with no valueless assignment, and a string containing a space in a format
with no quoted strings.

A list value behaves like a list. You can change, add, remove and reorder its elements, by assignment or with `append`,
`extend`, `insert`, `pop`, `sort` and the rest. The elements that stay keep their text, comments included, and a new
element is written like its neighbours, on their line or on a line of its own:
```python
config = FortranNMLParser().parse('''&data_nml
parameterD = 1,
             2  ! two
/''')
config["data_nml"]["parameterD"].append(3)
print(config)
```

This prints:

```text
&data_nml
parameterD = 1,
             2,
             3  ! two
/
```

A few caveats on the dict and list behaviour:
- A list keeps at least two elements, since a single value is a scalar. A scalar does not
  become a list, or the other way round, unless the parser takes a change of type (below).
- A list whose elements are all of one type keeps them so: a new element of another type raises
  `TypeError`.
- A value of another type raises `TypeError`, unless the parser was made to take it:
  `FortranNMLParser(type_changes="shape")` lets a scalar become a list and a list a scalar of the
  same type, and `type_changes="any"` lets any value take the place of any other. The new value is
  written where the old one was, the rest of its line kept.
- A list written with repeat counts (`3*1.0`), array qualifiers (`x(2) = …`) or skipped
  positions, or assigned more than once, can have its elements changed but not its length:
  delete the key and assign it again instead. The elements a repeat count stands for can only
  be changed together, all to the same value (`6*9.0` to `6*9.5`): to change one of them,
  delete the key and assign it again.
- Replacing an existing block wholesale raises `SyntaxError` — a block can be created and edited,
  but not swapped out.

Every parser works in the same way, and only the structure of the dict depends on the format. An FMS field table, for
instance, is read with the structure of the FMS YAML field table. A header is three levels of keys. A method of three
strings is a record, which holds its name under `"value"`, and the records that the file writes for a method make a
list:
```python
from access.config import FieldTableParser

config = FieldTableParser().parse('''"TRACER", "atmos_mod", "sphum"
    "longname", "specific humidity"
    "profile_type", "fixed", "surface_value=3.e-6" /
''')
print(dict(config["tracer"]["atmos_mod"]["sphum"]))
```

This prints:

```text
{'longname': 'specific humidity', 'profile_type': [{'value': 'fixed', 'surface_value': 3e-06}]}
```
A record is read only. To change it, assign a dict to its place in the list. A new field is written as a whole entry,
after the last entry of its type and model:
```python
profile = config["tracer"]["atmos_mod"]["sphum"]["profile_type"]
profile[0] = {**profile[0], "surface_value": 1e-5}
config["tracer"]["atmos_mod"]["liq_wat"] = {"longname": "cloud liquid specific humidity"}
print(config)
```

This prints:

```text
"TRACER", "atmos_mod", "sphum"
    "longname", "specific humidity"
    "profile_type", "fixed", "surface_value=1.e-5" /
"TRACER", "atmos_mod", "liq_wat"
    "longname", "cloud liquid specific humidity" /
```

A JSON file holds plain data, so you edit its dict directly, and the text is written again from it once it changes. The
formatting of the file is kept, down to which lists it wrote on one line:
```python
from access.config import JSONParser

config = JSONParser().parse('''{
    "name": "run",
    "levels": [1, 2, 3],
    "files": [
        "a.nc",
        "b.nc"
    ]
}
''')
config["dt"] = 900
config["levels"].append(4)
print(config)
```

This prints:

```text
{
    "name": "run",
    "levels": [1, 2, 3, 4],
    "files": [
        "a.nc",
        "b.nc"
    ],
    "dt": 900
}
```

### Parallelisation layouts

Everything a layout search needs is imported from `access.config`. Describe the model as a tree of components, and
iterate over the layouts that fit a number of cores:
```python
from access.config import Domain, FixedAllocation, ParallelComponent, RootAllocation, iter_layouts

model = ParallelComponent(
    "model",
    subcomponents=(
        ParallelComponent("atm", domain=Domain((192, 144))),
        ParallelComponent("ocn", domain=Domain((360, 300))),
    ),
)
allocations = RootAllocation(subcomponents={"atm": FixedAllocation(4)})
for layout in iter_layouts(model, 8, allocations=allocations):
    ocean = layout.find("ocn")
    print(ocean.n_cores, ocean.decomposition.grid.shape)
```

The search is lazy, because a model can have millions of layouts. A layout is turned into plain data, for example to
store it as JSON, with `layout.to_dict()`, and back with `ComponentLayout.from_dict`.

## Development installation

If you intend to contribute or modify the package, it is recommended to work inside a virtual environment.

1. Create and activate a virtual environment
```shell
# Create a virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate
```

2. Install in editable mode with development and test dependencies
```shell
pip install -e ".[devel,test]"
```
This will install the package in editable mode, meaning changes to the source code are reflected immediately without reinstallation. Development dependencies such as testing tools will also be installed.

3. Run the test suite
```shell
pytest
```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request if you’d like to add features, fix bugs, or improve documentation.

For significant contributions, we recommend discussing proposed changes in an issue before opening a pull request.

From release 1.0 on, the project follows the
[OneFlow](https://www.endoflineblog.com/oneflow-a-git-branching-model-and-workflow) git workflow, with `main` as its
only long-lived branch. The
[contributing page](https://access-config-utils.readthedocs.io/latest/developer-guide/contributing/) of the developer
guide describes it, together with the development setup and the checks that a pull request has to pass.

## License

This project is licensed under the Apache 2.0 License.
