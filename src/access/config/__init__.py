"""access-config-utils package."""

from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version

__version__ = "unknown"
with suppress(PackageNotFoundError):
    __version__ = version("access-config-utils")

from access.config.config_dict import Config, ConfigBlockList, ConfigList, ConfigRecord
from access.config.field_table import FieldTableParser
from access.config.fortran_nml import FortranNMLParser
from access.config.grammar_values import UnsupportedEntryError
from access.config.json_config import JSONConfig, JSONParser
from access.config.mom6_input import MOM6InputParser, MOM6OverrideParser
from access.config.nuopc_config import NUOPCParser
from access.config.nuopc_runseq import NUOPCRunSeqParser
from access.config.parallel_allocation_strategies import (
    FixedAllocation,
    FreeAllocation,
    RootAllocation,
    WeightedAllocation,
    WholeRangeAllocation,
)
from access.config.parallel_component import (
    ComponentLayout,
    CoreSharing,
    GroupConstraint,
    LocalConstraint,
    ParallelComponent,
)
from access.config.parallel_constraints import (
    DomainDivisibleByRanksConstraint,
    EqualCoresGroupConstraint,
    FixedThreadsPerRankConstraint,
    MaxThreadsPerRankConstraint,
    MaxWastedCoreFractionConstraint,
    MinSubdomainSizeConstraint,
    ProcessGridDimDivisibleConstraint,
    ProcessGridDimEvenConstraint,
    RankRatioGroupConstraint,
    SubdomainAspectRatioConstraint,
)
from access.config.parallel_domain import Domain, DomainDecompositionSpec
from access.config.parallel_layouts import iter_layouts
from access.config.parallel_mpi_grid import MPICartesianGrid
from access.config.parser import ConfigParser
from access.config.rose_conf import RoseConfig, RoseConfParser
from access.config.yaml_config import YAMLConfig, YAMLParser, YAMLStream

__all__ = [
    "Config",
    "ConfigBlockList",
    "ConfigList",
    "ConfigParser",
    "ConfigRecord",
    "FieldTableParser",
    "FortranNMLParser",
    "JSONConfig",
    "JSONParser",
    "MOM6InputParser",
    "MOM6OverrideParser",
    "UnsupportedEntryError",
    "YAMLConfig",
    "YAMLParser",
    "YAMLStream",
    "NUOPCParser",
    "NUOPCRunSeqParser",
    "RoseConfig",
    "RoseConfParser",
    # The layout search: the component tree, what a search yields, and the search itself
    "ParallelComponent",
    "ComponentLayout",
    "CoreSharing",
    "Domain",
    "DomainDecompositionSpec",
    "MPICartesianGrid",
    "LocalConstraint",
    "GroupConstraint",
    "iter_layouts",
    # The allocation strategies and the constraints that a study of the layout search writes
    "RootAllocation",
    "FixedAllocation",
    "WeightedAllocation",
    "FreeAllocation",
    "WholeRangeAllocation",
    "DomainDivisibleByRanksConstraint",
    "EqualCoresGroupConstraint",
    "FixedThreadsPerRankConstraint",
    "MaxThreadsPerRankConstraint",
    "MaxWastedCoreFractionConstraint",
    "MinSubdomainSizeConstraint",
    "ProcessGridDimDivisibleConstraint",
    "ProcessGridDimEvenConstraint",
    "RankRatioGroupConstraint",
    "SubdomainAspectRatioConstraint",
]
