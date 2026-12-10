# API reference

This reference is generated from the docstrings in the source code. Its pages follow the way the
package is organised: first the configuration files, then the parallelisation layouts, and finally
the internals of the parsers, which are for developers.

| Page | Modules | What they cover |
|---|---|---|
| [Configurations](configurations.md) | `config_dict`, `grammar_values` | The dict, list and record a file is read as, and the error raised for a value a format cannot write |
| [Parsers](parsers.md) | `parser`, `fortran_nml`, `mom6_input`, `nuopc_config`, `nuopc_runseq`, `field_table`, `rose_conf` | The base class of the parsers built on a grammar, and the parser of each format |
| [YAML and JSON](yaml-json.md) | `yaml_config`, `json_config` | The parsers that wrap ruamel.yaml and `json` |
| [Components and layouts](parallel-components.md) | `parallel_component`, `parallel_domain`, `parallel_mpi_grid` | Component trees, the layouts found for them, domains and grids of ranks |
| [Allocation strategies](allocation-strategies.md) | `parallel_allocation_strategies` | How the cores of a parent are divided among its sub-components |
| [Constraints](constraints.md) | `parallel_constraints` | The ready-made rules for filtering layouts |
| [Layout search](layout-search.md) | `parallel_layouts` | `iter_layouts`, which runs a search |
| [Grammars](internals/grammar.md) | `grammar_contract`, `grammar_values`, `grammar_compiled` | What a grammar declares, and what it is compiled into |
| [Parse trees](internals/parse-tree.md) | `tree_navigation`, `tree_edits`, `tree_reader` | Reading a parse tree, changing one, and turning one into a reference per key |
| [Entry synthesis](internals/entry-synthesis.md) | `entry_fragments`, `entry_style`, `entry_render` | The text of an entry the file does not have yet |
| [Editing](internals/editing.md) | `list_layout`, `config_insert`, `config_resize`, `config_store` | Adding an entry, resizing a list, and the tree behind a configuration |

All module names are relative to `access.config`.

## What to import from where

You import everything that you call or build from the package itself: the parsers, the types that a
parsed configuration is made of, and the whole of the layout search:

```python
from access.config import (
    Config,
    ConfigBlockList,
    ConfigList,
    ConfigParser,
    ConfigRecord,
    FieldTableParser,
    FortranNMLParser,
    JSONConfig,
    JSONParser,
    MOM6InputParser,
    MOM6OverrideParser,
    NUOPCParser,
    NUOPCRunSeqParser,
    RoseConfig,
    RoseConfParser,
    UnsupportedEntryError,
    YAMLConfig,
    YAMLParser,
    YAMLStream,
)
from access.config import (
    ComponentLayout,
    CoreSharing,
    Domain,
    DomainDecompositionSpec,
    GroupConstraint,
    LocalConstraint,
    MPICartesianGrid,
    ParallelComponent,
    iter_layouts,
)
from access.config import FixedAllocation, FreeAllocation, RootAllocation, SubdomainAspectRatioConstraint
```

The strategies are `RootAllocation`, `FixedAllocation`, `WeightedAllocation`, `FreeAllocation` and
`WholeRangeAllocation`, and every constraint of `parallel_constraints` is exported too. The modules
are where each of these is defined and documented, and importing from them works as well, but only
an import from `access.config` is covered by the [versioning
policy](../developer-guide/contributing.md#releases): a name can move to another module in any
release. The package ships a `py.typed` marker, so a type checker reads its annotations.

The internals are documented for developers. They are not a stable interface, and can change from
one version to the next.
