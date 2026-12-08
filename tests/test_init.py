# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0
"""Tests for what the package itself exports."""

import inspect

import access.config
from access.config import (
    parallel_allocation_strategies,
    parallel_component,
    parallel_constraints,
    parallel_domain,
    parallel_layouts,
    parallel_mpi_grid,
)
from access.config.parallel_component import GroupConstraint, LocalConstraint


def test_every_name_listed_is_exported() -> None:
    """Test that ``__all__`` names only what the package has."""
    assert all(hasattr(access.config, name) for name in access.config.__all__)


def test_the_allocation_strategies_are_exported() -> None:
    """Test that every strategy a caller writes is importable from the package.

    The abstract base is not: a strategy tree is written with the root and the modes.
    """
    modes = set(parallel_allocation_strategies.__all__) - {"AllocationStrategy"}

    assert modes <= set(access.config.__all__)
    assert all(getattr(access.config, name) is getattr(parallel_allocation_strategies, name) for name in modes)


def test_the_constraints_are_exported() -> None:
    """Test that every constraint of ``parallel_constraints`` is exported by the package."""
    constraints = {
        name
        for name, value in vars(parallel_constraints).items()
        if inspect.isclass(value)
        and value.__module__ == parallel_constraints.__name__
        and issubclass(value, (LocalConstraint, GroupConstraint))
    }

    assert len(constraints) == 10
    assert constraints <= set(access.config.__all__)
    assert all(getattr(access.config, name) is getattr(parallel_constraints, name) for name in constraints)


def test_the_layout_search_is_exported() -> None:
    """Test that a layout search is written from the package alone.

    The component tree, what a search yields and the search itself are each defined in a
    module of their own, and a caller should not have to know which.
    """
    names = {
        "ParallelComponent": parallel_component,
        "ComponentLayout": parallel_component,
        "CoreSharing": parallel_component,
        "LocalConstraint": parallel_component,
        "GroupConstraint": parallel_component,
        "Domain": parallel_domain,
        "DomainDecompositionSpec": parallel_domain,
        "MPICartesianGrid": parallel_mpi_grid,
        "iter_layouts": parallel_layouts,
    }

    assert set(names) <= set(access.config.__all__)
    assert all(getattr(access.config, name) is getattr(module, name) for name, module in names.items())


def test_what_a_parser_returns_is_exported() -> None:
    """Test that the type every parser returns is importable from the package."""
    assert {"Config", "YAMLConfig", "YAMLStream", "JSONConfig", "RoseConfig"} <= set(access.config.__all__)
