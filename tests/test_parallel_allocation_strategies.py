# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0
"""Tests for access.config.parallel_allocation_strategies (the allocation modes)."""

import dataclasses
import logging
import re
import typing
from unittest.mock import MagicMock, Mock

import pytest

from access.config.parallel_allocation_strategies import (
    AllocationStrategy,
    FixedAllocation,
    FreeAllocation,
    RootAllocation,
    WeightedAllocation,
    WholeRangeAllocation,
    iter_core_splits,
    iter_shared_core_shares,
    resolve_root_strategy,
)
from access.config.parallel_component import CoreSharing, GroupConstraint, LocalConstraint

# ---------------------------------------------------------------------------
# Mock components
# ---------------------------------------------------------------------------
#
# This module never touches a real ParallelComponent: it reads ``.name``,
# ``.subcomponents`` and ``.core_sharing`` off whatever it is handed and nothing else, so
# a mock carrying those three is a faithful stand-in. ``subcomponents`` is a tuple, as the
# real type declares, so the mock cannot quietly accept a shape the real one would reject,
# and ``core_sharing`` is PARTITIONED, the real type's default.


def component(name: str, *subcomponents: MagicMock) -> MagicMock:
    """A mock component tree node: a name, and the direct children below it."""
    comp = MagicMock()
    comp.name = name  # assigned, never passed: ``name=`` is reserved by Mock itself
    comp.subcomponents = subcomponents
    comp.core_sharing = CoreSharing.PARTITIONED
    return comp


# ---------------------------------------------------------------------------
# Sibling-group scheduling
# ---------------------------------------------------------------------------


def _splits(strategy: AllocationStrategy, names: tuple[str, ...], parent_cores: int) -> list[tuple[int, ...]]:
    """Resolve *names* against *strategy* and split *parent_cores* among them."""
    return list(iter_core_splits(strategy.strategies_for(names), parent_cores, names))


class TestIterCoreSplits:
    def test_splits_are_positional_and_named(self) -> None:
        """Splits line up with the names given, whatever order the modes appear in."""
        strategy = FreeAllocation(
            subcomponents={
                "a": FixedAllocation(n_cores=2),
                "b": FreeAllocation(),
                "c": FreeAllocation(min_cores=1),
            }
        )
        splits = _splits(strategy, ("a", "b", "c"), 6)

        # "a" is pinned at 2; "b" and "c" divide what is left.
        assert all(split[0] == 2 for split in splits)
        assert all(sum(split) <= 6 for split in splits)
        assert (2, 1, 3) in splits

    def test_weighted_siblings_share_one_multiplier(self) -> None:
        strategy = FreeAllocation(subcomponents={"a": WeightedAllocation(weight=3), "b": WeightedAllocation(weight=2)})
        # k runs while k * (3 + 2) fits the budget, so 15 gives exactly three options.
        assert _splits(strategy, ("a", "b"), 15) == [(3, 2), (6, 4), (9, 6)]

    def test_no_split_when_fixed_allocations_overspend(self) -> None:
        strategy = FreeAllocation(subcomponents={"a": FixedAllocation(n_cores=8), "b": FixedAllocation(n_cores=8)})
        assert _splits(strategy, ("a", "b"), 4) == []


class TestIterSharedCoreShares:
    """Assigning cores to siblings that take turns on one range instead of dividing it.

    The rule that shapes the result is that they must cover the range: a shared parent may
    leave no core idle, so a combination the siblings do not fill is never offered.
    """

    @staticmethod
    def _shares(strategies: list[AllocationStrategy], parent_cores: int, offsets: list[int]) -> list[tuple[int, ...]]:
        names = [f"c{i}" for i in range(len(strategies))]
        return list(iter_shared_core_shares(strategies, parent_cores, names, offsets))

    def test_each_sibling_is_offered_every_count_that_covers_the_range(self) -> None:
        """The interior is a product, less the combinations that leave a core idle."""

        shares = self._shares([FreeAllocation(max_cores=2), FreeAllocation(max_cores=2)], 2, [0, 0])
        assert shares == [(1, 2), (2, 1), (2, 2)], "(1, 1) would leave core 1 to nobody"

    def test_siblings_may_cover_the_range_between_them(self) -> None:
        shares = self._shares([FixedAllocation(4), FixedAllocation(4)], 8, [0, 4])
        assert shares == [(4, 4)]

    def test_rejects_a_gap_between_two_siblings(self) -> None:
        """Nothing sits on cores 4 to 7, so there is no assignment at all."""

        assert self._shares([FixedAllocation(4), FixedAllocation(4)], 12, [0, 8]) == []

    def test_rejects_a_range_no_sibling_starts_at(self) -> None:
        """Core 0 is uncoverable once every sibling starts past it."""

        assert self._shares([FreeAllocation(), FreeAllocation()], 8, [2, 4]) == []

    def test_rejects_a_range_the_siblings_cannot_fill(self) -> None:
        assert self._shares([FixedAllocation(4), FreeAllocation(max_cores=2)], 6, [0, 0]) == []

    def test_counts_come_back_in_declaration_order(self) -> None:
        """The walk sorts the siblings by offset, and has to undo that before yielding.

        Here the sibling declared second is the one that starts first, so a result left in
        offset order would pair each count with the wrong sibling.
        """

        shares = self._shares([FixedAllocation(6), FixedAllocation(4)], 10, [4, 0])
        assert shares == [(6, 4)], "the first entry is the sibling declared first, at offset 4"

    def test_an_offset_leaves_a_sibling_less_of_the_range(self) -> None:
        shares = self._shares([FixedAllocation(8), FreeAllocation()], 8, [0, 6])
        assert shares == [(8, 1), (8, 2)]

    def test_a_sibling_that_cannot_fit_leaves_no_assignment(self) -> None:
        """An empty range from a fixed count that does not fit needs no special case."""

        assert self._shares([FixedAllocation(4), FixedAllocation(12)], 8, [0, 0]) == []

    def test_weighted_siblings_cannot_be_allocated(self) -> None:
        with pytest.raises(ValueError, match="cannot allocate 'c1'"):
            self._shares([FixedAllocation(4), WeightedAllocation(weight=1)], 4, [0, 0])


class TestWholeRangeAllocation:
    """The mode for a sub-component spanning all of the range its parent shares."""

    def test_offers_the_whole_range_as_one_count(self) -> None:
        assert WholeRangeAllocation()._shared_core_range(275) == range(275, 276)

    def test_an_offset_leaves_it_the_rest_of_the_range(self) -> None:
        """The caller subtracts the offset first, so this is the rest of the range."""

        assert WholeRangeAllocation()._shared_core_range(275 - 100) == range(175, 176)

    @pytest.mark.parametrize("parent_cores", [0, -1])
    def test_nothing_left_offers_no_count_rather_than_zero(self, parent_cores: int) -> None:
        """A sub-component starting at or past the end of the range has no count to take."""

        assert list(WholeRangeAllocation()._shared_core_range(parent_cores)) == []

    def test_it_states_no_size_of_its_own(self) -> None:
        """The size it describes is the parent's, so there is no field to write one in."""

        names = {f.name for f in dataclasses.fields(WholeRangeAllocation)}
        assert names == {f.name for f in dataclasses.fields(AllocationStrategy)}
        assert not names & {"n_cores", "core_fraction", "weight", "min_cores", "max_cores"}

    def test_shares_the_whole_range_with_a_sibling(self) -> None:
        strategies = [WholeRangeAllocation(), FixedAllocation(4)]
        assert list(iter_shared_core_shares(strategies, 12, ["a", "b"], [0, 8])) == [(12, 4)]

    def test_it_refuses_a_divided_budget(self) -> None:
        strategy = FreeAllocation(subcomponents={"a": WholeRangeAllocation(), "b": FreeAllocation()})
        with pytest.raises(ValueError, match="means nothing under a parent that divides its cores"):
            _splits(strategy, ("a", "b"), 8)

    def test_the_refusal_surfaces_on_the_call(self) -> None:
        """Not a generator, so a caller that never iterates still sees the error."""

        with pytest.raises(ValueError, match="WholeRangeAllocation"):
            WholeRangeAllocation._iter_core_shares([WholeRangeAllocation()], 8)


# ---------------------------------------------------------------------------
# AllocationStrategy
# ---------------------------------------------------------------------------


class TestAllocationStrategy:
    # --- The abstract base ---

    def test_base_class_cannot_be_instantiated(self) -> None:
        # The mode is the type, so there is no mode-less strategy to construct.
        with pytest.raises(TypeError, match="abstract"):
            AllocationStrategy()  # type: ignore[abstract]

    def test_modes_holding_the_same_number_are_distinct(self) -> None:
        # Both hold "4", but they mean different things and must not be conflated in the
        # enumerator's subtree memo. Inequality is what the memo relies on: two modes may
        # legitimately share a hash bucket, and __eq__ is what separates them there.
        fixed = FixedAllocation(n_cores=4)
        free = FreeAllocation(min_cores=4, max_cores=4)
        assert fixed != free

    def test_resolve_thread_range_prefers_its_own(self) -> None:
        assert FreeAllocation(thread_range=(2, 4)).resolve_thread_range((1, 1)) == (2, 4)

    def test_resolve_thread_range_falls_back_to_inherited(self) -> None:
        assert FreeAllocation().resolve_thread_range((1, 8)) == (1, 8)

    def test_invalid_strategy_thread_range_raises(self) -> None:
        with pytest.raises(ValueError, match="AllocationStrategy.thread_range maximum"):
            FreeAllocation(thread_range=(4, 2))

        with pytest.raises(ValueError, match="AllocationStrategy.thread_range minimum"):
            FreeAllocation(thread_range=(0, 2))

    def test_strategies_for_orders_by_name(self) -> None:
        spec = FreeAllocation(subcomponents={"ocn": FixedAllocation(n_cores=4), "atm": FreeAllocation()})
        atm, ocn = spec.strategies_for(("atm", "ocn"))
        assert atm == FreeAllocation()
        assert ocn == FixedAllocation(n_cores=4)

    def test_strategies_for_has_no_default_mode(self) -> None:
        # resolve_root_strategy has filled every default in by the time the enumerator asks,
        # so a bare KeyError is the right answer rather than a mode invented here.
        spec = FreeAllocation(subcomponents={"ocn": FixedAllocation(n_cores=4)})
        with pytest.raises(KeyError, match="atm"):
            spec.strategies_for(("atm", "ocn"))

    # --- Fixed mode ---

    def test_fixed_valid(self) -> None:
        spec = FixedAllocation(n_cores=12)
        assert spec.n_cores == 12
        assert spec.subcomponents == {}

    def test_fixed_accepts_its_core_count_positionally(self) -> None:
        assert FixedAllocation(12) == FixedAllocation(n_cores=12)

    def test_fixed_zero_raises(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            FixedAllocation(n_cores=0)

    def test_fixed_negative_raises(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            FixedAllocation(n_cores=-4)

    def test_fixed_takes_a_fraction_instead_of_a_count(self) -> None:
        spec = FixedAllocation(core_fraction=0.25)
        assert spec.core_fraction == 0.25
        # The count is not knowable until the budget is: nothing here has seen one yet.
        assert spec.n_cores is None

    def test_fixed_needs_one_of_the_two(self) -> None:
        with pytest.raises(ValueError, match="exactly one of n_cores and core_fraction"):
            FixedAllocation()

    def test_fixed_refuses_both_at_once(self) -> None:
        # They say the same thing, so stating both is a contradiction waiting to happen
        # rather than a count with a fallback.
        with pytest.raises(ValueError, match="exactly one of n_cores and core_fraction"):
            FixedAllocation(n_cores=4, core_fraction=0.25)

    @pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5])
    def test_fixed_fraction_outside_the_unit_range_raises(self, fraction: float) -> None:
        with pytest.raises(ValueError, match=r"core_fraction must be in \(0.0, 1.0\]"):
            FixedAllocation(core_fraction=fraction)

    def test_fixed_fraction_of_the_whole_budget_is_allowed(self) -> None:
        assert FixedAllocation(core_fraction=1.0).core_fraction == 1.0

    # --- Weighted mode ---

    def test_weight_valid(self) -> None:
        spec = WeightedAllocation(weight=3)
        assert spec.weight == 3

    def test_weight_zero_raises(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            WeightedAllocation(weight=0)

    def test_weight_negative_raises(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            WeightedAllocation(weight=-1)

    def test_equal_proportions_written_differently_enumerate_alike(self) -> None:
        # The point of reducing: only the ratio between siblings is a request, so no
        # spelling of it is privileged. Compared as whole enumerations, since a difference
        # in which budgets fit is exactly the bug this guards against.
        reduced = [WeightedAllocation(3), WeightedAllocation(2)]
        unreduced = [WeightedAllocation(6), WeightedAllocation(4)]
        for budget in range(1, 26):
            assert list(WeightedAllocation._iter_core_shares(reduced, budget)) == list(
                WeightedAllocation._iter_core_shares(unreduced, budget)
            )

    def test_an_unreduced_proportion_fits_the_budget_its_reduction_fits(self) -> None:
        # Six cores cannot be split 6:4 as written, but that is not what 6:4 asks for.
        allocs = [WeightedAllocation(6), WeightedAllocation(4)]
        assert list(WeightedAllocation._iter_core_shares(allocs, 6)) == [(3, 2)]

    def test_a_lone_weight_is_not_reduced(self) -> None:
        # With no sibling to be in proportion to there is nothing to reduce against, and
        # reducing it alone would leave the weight meaning nothing: (1,), (2,), ... instead.
        allocs = [WeightedAllocation(2)]
        assert list(WeightedAllocation._iter_core_shares(allocs, 5)) == [(2,), (4,)]

    # --- Free mode ---

    def test_free_core_range_is_capped_by_max_cores(self) -> None:
        assert FreeAllocation(min_cores=2, max_cores=4)._core_range(10) == range(2, 5)

    def test_free_core_range_is_capped_by_the_budget(self) -> None:
        assert FreeAllocation(min_cores=2, max_cores=9)._core_range(3) == range(2, 4)

    def test_free_core_range_is_unbounded_without_max_cores(self) -> None:
        assert FreeAllocation(min_cores=2)._core_range(5) == range(2, 6)

    def test_free_core_range_is_empty_when_min_cores_does_not_fit(self) -> None:
        assert list(FreeAllocation(min_cores=4)._core_range(2)) == []

    def test_free_core_range_steps_through_the_band(self) -> None:
        assert FreeAllocation(min_cores=100, max_cores=200, core_step=10)._core_range(500) == range(100, 201, 10)

    def test_free_core_range_steps_in_multiples_not_offsets_from_the_floor(self) -> None:
        """The step says what a count may be, not where counting starts.

        min_cores defaults to 1, so counting from the floor would give 1, 11, 21 - which is
        not what anyone writing a granularity of 10 means.
        """

        assert FreeAllocation(max_cores=200, core_step=10)._core_range(500) == range(10, 201, 10)

    def test_free_core_range_rounds_a_floor_off_the_grid_up(self) -> None:
        assert FreeAllocation(min_cores=105, core_step=10)._core_range(140) == range(110, 141, 10)

    def test_free_core_range_steps_onto_whole_nodes_without_a_floor(self) -> None:
        """The point of counting in multiples: a node size needs no matching floor."""

        assert FreeAllocation(max_cores=200, core_step=48)._core_range(500) == range(48, 201, 48)

    def test_free_core_range_is_unchanged_by_the_default_step(self) -> None:
        """Every integer divides 1, so the stepped form is also the unstepped one."""

        assert FreeAllocation(min_cores=2, max_cores=4, core_step=1)._core_range(10) == range(2, 5)

    def test_free_core_range_steps_from_a_fraction_derived_floor(self) -> None:
        """The step applies to the resolved counts, so it still lands on round numbers."""

        resolved = FreeAllocation(min_core_fraction=0.45, core_step=10)._resolve_fractions(416)
        assert resolved.min_cores == 187
        assert resolved._core_range(416) == range(190, 417, 10)

    def test_free_step_below_one_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="core_step must be >= 1"):
            FreeAllocation(core_step=0)

    def test_free_bounds_holding_no_multiple_of_the_step_are_rejected(self) -> None:
        """Refused outright: a search a step emptied is the hardest kind to explain."""

        with pytest.raises(ValueError, match="admits no core count"):
            FreeAllocation(min_cores=101, max_cores=109, core_step=10)

    def test_free_fraction_bounds_holding_no_multiple_are_rejected_on_resolution(self) -> None:
        """The bounds only fail on a particular budget, so this cannot be caught earlier."""

        # On 1000 cores these resolve to min_cores=101 and max_cores=109: no multiple of 10.
        band = FreeAllocation(min_core_fraction=0.1015, max_core_fraction=0.1085, core_step=10)
        with pytest.raises(ValueError, match="admits no core count"):
            band._resolve_fractions(1000)

    def test_free_defaults(self) -> None:
        spec = FreeAllocation()
        assert spec.min_cores == 1
        assert spec.max_cores is None

    def test_free_explicit_bounds(self) -> None:
        spec = FreeAllocation(min_cores=4, max_cores=16)
        assert spec.min_cores == 4
        assert spec.max_cores == 16

    def test_free_equal_bounds(self) -> None:
        spec = FreeAllocation(min_cores=8, max_cores=8)
        assert spec.min_cores == spec.max_cores == 8

    def test_free_zero_min_raises(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            FreeAllocation(min_cores=0)

    def test_free_max_less_than_min_raises(self) -> None:
        with pytest.raises(ValueError, match="max_cores"):
            FreeAllocation(min_cores=4, max_cores=2)

    def test_free_takes_fractional_bounds(self) -> None:
        spec = FreeAllocation(min_core_fraction=0.45, max_core_fraction=0.55)
        assert (spec.min_core_fraction, spec.max_core_fraction) == (0.45, 0.55)
        # The absolute bounds keep their defaults: the fractions have not been resolved.
        assert (spec.min_cores, spec.max_cores) == (1, None)

    @pytest.mark.parametrize("field", ["min_core_fraction", "max_core_fraction"])
    @pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5])
    def test_free_fraction_outside_the_unit_range_raises(self, field: str, fraction: float) -> None:
        with pytest.raises(ValueError, match=rf"{field} must be in \(0.0, 1.0\]"):
            FreeAllocation(**{field: fraction})

    def test_free_max_fraction_less_than_min_fraction_raises(self) -> None:
        with pytest.raises(ValueError, match="max_core_fraction"):
            FreeAllocation(min_core_fraction=0.5, max_core_fraction=0.25)

    def test_free_mixes_absolute_and_fractional_bounds(self) -> None:
        # Legal at construction; what they come to together is settled on resolution.
        spec = FreeAllocation(min_cores=8, max_core_fraction=0.5)
        assert (spec.min_cores, spec.max_core_fraction) == (8, 0.5)

    # --- Subcomponents and constraints ---

    def test_with_subcomponents(self) -> None:
        child_a = FreeAllocation()
        child_b = FixedAllocation(n_cores=12)
        parent = FreeAllocation(subcomponents={"a": child_a, "b": child_b})
        assert len(parent.subcomponents) == 2
        assert parent.subcomponents["b"].n_cores == 12

    def test_with_local_constraints(self) -> None:
        # Which constraint it is does not matter: the field only has to hold it unchanged.
        c = Mock(spec=LocalConstraint)
        spec = FreeAllocation(local_constraints=(c,))
        assert spec.local_constraints == (c,)

    def test_group_constraints_default_empty(self) -> None:
        spec = FreeAllocation()
        assert spec.group_constraints == ()

    def test_with_group_constraints(self) -> None:
        gc = Mock(spec=GroupConstraint)
        spec = FreeAllocation(group_constraints=(gc,))
        assert spec.group_constraints == (gc,)

    def test_frozen(self) -> None:
        spec = FreeAllocation()
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.n_cores = 4  # type: ignore[misc]

    def test_equal_strategies_hash_equal(self) -> None:
        # subcomponents is excluded from the hash (it is an unhashable mapping), so the
        # hash/eq contract is upheld by equality: equal strategies must hash equal.
        child = FixedAllocation(n_cores=2)
        spec_a = FreeAllocation(subcomponents={"child": child})
        spec_b = FreeAllocation(subcomponents={"child": child})
        assert spec_a == spec_b
        assert hash(spec_a) == hash(spec_b)

    def test_equality_still_compares_the_subtree(self) -> None:
        # The hash ignores subcomponents, so equality is the only thing keeping two
        # differently-shaped strategies apart in the enumerator's subtree memo.
        spec_a = FreeAllocation(subcomponents={"child": FixedAllocation(n_cores=2)})
        spec_b = FreeAllocation(subcomponents={"child": FixedAllocation(n_cores=3)})
        assert spec_a != spec_b

    def test_subcomponents_are_copied(self) -> None:
        # The mapping must be snapshotted, not proxied: mutating the caller's dict
        # afterwards must not change a frozen instance or what it compares equal to.
        subs = {"a": FixedAllocation(n_cores=4)}
        spec = FreeAllocation(subcomponents=subs)

        subs["b"] = FixedAllocation(n_cores=8)

        assert set(spec.subcomponents) == {"a"}
        assert spec == FreeAllocation(subcomponents={"a": FixedAllocation(n_cores=4)})

    def test_subcomponents_view_is_read_only(self) -> None:
        spec = FreeAllocation(subcomponents={"a": FixedAllocation(n_cores=4)})
        with pytest.raises(TypeError):
            spec.subcomponents["b"] = FixedAllocation(n_cores=8)  # type: ignore[index]


# ---------------------------------------------------------------------------
# The root
# ---------------------------------------------------------------------------


class TestRootAllocation:
    """The root cannot size itself, and no other mode can be the root."""

    @pytest.mark.parametrize(
        "field",
        [
            "n_cores",
            "weight",
            "min_cores",
            "max_cores",
            "core_fraction",
            "min_core_fraction",
            "max_core_fraction",
        ],
    )
    def test_it_cannot_state_a_size(self, field: str) -> None:
        # Not rejected at construction - unwritable. Every sizing field belongs to a mode
        # that takes a *share* of a parent's cores, which the root never does.
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{field}'"):
            RootAllocation(**{field: 4})  # type: ignore[arg-type]

    def test_it_keeps_the_fields_a_root_may_set(self) -> None:
        root = RootAllocation(thread_range=(1, 4), subcomponents={"a": FreeAllocation()})
        assert root.thread_range == (1, 4)
        assert root.strategies_for(("a",)) == (FreeAllocation(),)

    def test_it_refuses_to_take_a_share(self) -> None:
        # Unreachable through the scheduler, which trips on the missing _phase first, so
        # this is the answer to calling it directly.
        with pytest.raises(TypeError, match="cannot be nested under another strategy"):
            RootAllocation._iter_core_shares([RootAllocation()], 8)

    def test_nesting_one_fails_by_name(self) -> None:
        strategy = RootAllocation(subcomponents={"a": RootAllocation(), "b": FreeAllocation()})
        with pytest.raises(AttributeError, match="RootAllocation"):
            _splits(strategy, ("a", "b"), 4)


# ---------------------------------------------------------------------------
# Fractional bounds
# ---------------------------------------------------------------------------


class TestFractionalBounds:
    """What a share of the budget comes to once the budget is known."""

    # --- Fixed ---

    def test_a_fixed_fraction_resolves_to_a_count(self) -> None:
        assert FixedAllocation(core_fraction=0.25)._resolve_fractions(416).n_cores == 104

    def test_a_fixed_fraction_rounds_down(self) -> None:
        # Half of 51 cores is 25.5, and 25 is the half that two siblings can both have.
        assert FixedAllocation(core_fraction=0.5)._resolve_fractions(51).n_cores == 25

    @pytest.mark.parametrize("fractions", [(0.5, 0.5), (0.5, 0.25, 0.25), (1 / 3, 1 / 3, 1 / 3), (0.15, 0.85)])
    def test_fixed_siblings_that_fit_the_budget_keep_fitting_it(self, fractions: tuple[float, ...]) -> None:
        # The property rounding down is here for: shares that fit resolve to counts that
        # fit, at every total. Rounding to the nearest count instead puts two half-shares
        # at 26 cores each on 51, and the search finds nothing on every odd total.
        for total_cores in range(len(fractions), 500):
            resolved = [FixedAllocation(core_fraction=f)._resolve_fractions(total_cores).n_cores for f in fractions]
            assert sum(resolved) <= total_cores, f"{fractions} over-subscribe {total_cores} cores as {resolved}"

    def test_a_resolved_fixed_allocation_states_no_fraction(self) -> None:
        # Resolution replaces the fraction rather than adding to it, so what comes out is
        # an ordinary FixedAllocation and nothing downstream can tell the difference.
        resolved = FixedAllocation(core_fraction=0.25)._resolve_fractions(416)
        assert resolved == FixedAllocation(n_cores=104)

    def test_a_fixed_fraction_never_resolves_below_one_core(self) -> None:
        # 1% of 20 cores is a fifth of a core; a component still needs one.
        assert FixedAllocation(core_fraction=0.01)._resolve_fractions(20).n_cores == 1

    # --- Free ---

    def test_free_bounds_round_outwards(self) -> None:
        # Rounding the pair outwards is what keeps the share it brackets inside the band:
        # half of 415 is 207.5, and both 207 and 208 are within a hair of half the machine.
        resolved = FreeAllocation(min_core_fraction=0.5, max_core_fraction=0.5)._resolve_fractions(415)
        assert (resolved.min_cores, resolved.max_cores) == (207, 208)

    def test_a_share_that_lands_on_a_whole_number_stays_there(self) -> None:
        # 0.29 * 100 is 28.999999999999996, and flooring that would say 28.
        resolved = FreeAllocation(min_core_fraction=0.29)._resolve_fractions(100)
        assert resolved.min_cores == 29

    def test_a_free_fraction_never_resolves_below_one_core(self) -> None:
        assert FreeAllocation(min_core_fraction=0.001)._resolve_fractions(100).min_cores == 1

    def test_one_fractional_bound_leaves_the_other_alone(self) -> None:
        resolved = FreeAllocation(min_core_fraction=0.5)._resolve_fractions(400)
        assert (resolved.min_cores, resolved.max_cores) == (200, None)

    def test_an_absolute_minimum_is_a_floor_under_the_fraction(self) -> None:
        # "a tenth of the machine, but never fewer than 64 cores"
        guarded = FreeAllocation(min_cores=64, min_core_fraction=0.1)
        assert guarded._resolve_fractions(400).min_cores == 64
        assert guarded._resolve_fractions(4000).min_cores == 400

    def test_an_absolute_maximum_is_a_cap_over_the_fraction(self) -> None:
        guarded = FreeAllocation(max_cores=64, max_core_fraction=0.1)
        assert guarded._resolve_fractions(400).max_cores == 40
        assert guarded._resolve_fractions(4000).max_cores == 64

    def test_bounds_that_cross_on_this_budget_are_rejected(self) -> None:
        # Contradictory only at this size, which is exactly what makes it worth saying out
        # loud: left alone it would surface much later as a search that found nothing.
        crossing = FreeAllocation(min_cores=40, max_core_fraction=0.01)
        with pytest.raises(ValueError, match=r"min_cores=40 and max_cores=4, which admits no core count"):
            crossing._resolve_fractions(400)

    def test_a_crossing_bound_names_where_it_is(self) -> None:
        tree = RootAllocation(subcomponents={"a": FreeAllocation(min_cores=40, max_core_fraction=0.01)})
        with pytest.raises(ValueError, match=r"FreeAllocation at root.a: on 400 core\(s\)"):
            tree._resolve_fractions(400)

    # --- The tree ---

    def test_a_tree_without_fractions_is_handed_straight_back(self) -> None:
        # Identity, not equality: an untouched search must cost nothing, and a caller that
        # kept a reference still holds the object being searched under.
        tree = RootAllocation(
            subcomponents={"a": FixedAllocation(n_cores=4), "b": FreeAllocation(min_cores=2, max_cores=8)}
        )
        assert tree._resolve_fractions(400) is tree

    def test_a_fraction_anywhere_rebuilds_the_branch_holding_it(self) -> None:
        untouched = FixedAllocation(n_cores=4)
        tree = RootAllocation(
            subcomponents={
                "a": untouched,
                "b": FreeAllocation(subcomponents={"c": FreeAllocation(max_core_fraction=0.5)}),
            }
        )

        resolved = tree._resolve_fractions(400)

        assert resolved is not tree
        # Only the branch that held a fraction is rebuilt; the rest is the same object.
        assert resolved.subcomponents["a"] is untouched
        assert resolved.subcomponents["b"].subcomponents["c"].max_cores == 200

    def test_a_mode_that_cannot_hold_a_fraction_is_left_as_it_is(self) -> None:
        weighted = WeightedAllocation(weight=3)
        assert weighted._resolve_fractions(400) is weighted

    def test_a_resolved_tree_is_still_a_usable_memo_key(self) -> None:
        # The enumerator keys its subtree memo on the strategy object, so a rebuilt tree
        # has to hash and compare like the equivalent hand-written one.
        resolved = RootAllocation(subcomponents={"a": FixedAllocation(core_fraction=0.5)})._resolve_fractions(400)
        expected = RootAllocation(subcomponents={"a": FixedAllocation(n_cores=200)})

        assert resolved == expected
        assert hash(resolved) == hash(expected)
        assert {resolved: "memo"}[expected] == "memo"


# ---------------------------------------------------------------------------
# resolve_root_strategy
# ---------------------------------------------------------------------------


class TestResolveRootStrategy:
    """The published entry point ``parallel_layouts`` uses to settle the root strategy."""

    def test_none_builds_an_all_free_tree_under_a_root(self) -> None:
        root = component("r", component("a"), component("b"))
        resolved = resolve_root_strategy(root, None, 16)
        assert resolved == RootAllocation(subcomponents={"a": FreeAllocation(), "b": FreeAllocation()})

    def test_a_valid_strategy_is_returned_unchanged(self) -> None:
        comp = component("r", component("a"))
        given = RootAllocation(subcomponents={"a": FixedAllocation(n_cores=4)})
        assert resolve_root_strategy(comp, given, 16) is given

    @pytest.mark.parametrize(
        "allocations",
        [FixedAllocation(n_cores=4), WeightedAllocation(weight=2), FreeAllocation(max_cores=8), FreeAllocation()],
    )
    def test_only_a_root_allocation_may_be_the_root(self, allocations: AllocationStrategy) -> None:
        # Even an unbounded FreeAllocation is refused: the type is the contract, so there
        # is no per-mode judgement about which fields happen to have been left alone.
        comp = component("r")
        with pytest.raises(TypeError, match="allocations must be a RootAllocation"):
            resolve_root_strategy(comp, allocations, 16)

    def test_a_component_left_out_takes_the_default_of_its_parent(self) -> None:
        """Test that a component left out takes the default of its parent's kind."""
        # Whole range where siblings take turns on one range, free where they divide it, and
        # the default's own sub-components are completed by the same rule.
        shared = component("shared", component("cpl"), component("ice"))
        shared.core_sharing = CoreSharing.SHARED
        comp = component("r", component("ocn"), shared)
        given = RootAllocation(subcomponents={"ocn": FixedAllocation(n_cores=12)})

        resolved = resolve_root_strategy(comp, given, 16)

        assert resolved == RootAllocation(
            subcomponents={
                "ocn": FixedAllocation(n_cores=12),
                "shared": FreeAllocation(subcomponents={"cpl": WholeRangeAllocation(), "ice": WholeRangeAllocation()}),
            }
        )
        assert given.subcomponents == {"ocn": FixedAllocation(n_cores=12)}, "the caller's tree is left as it was"

    def test_a_default_is_given_at_any_depth(self) -> None:
        """Test that a component left out below the root is completed too."""
        comp = component("r", component("mid", component("a"), component("b")))
        given = RootAllocation(subcomponents={"mid": FreeAllocation(subcomponents={"a": FixedAllocation(n_cores=2)})})

        mid = resolve_root_strategy(comp, given, 16).subcomponents["mid"]

        assert mid.subcomponents == {"a": FixedAllocation(n_cores=2), "b": FreeAllocation()}

    def test_an_unknown_name_below_the_root_is_refused_with_its_path(self) -> None:
        """Test that a misspelt name one level down names the strategy it is in."""
        comp = component("r", component("mid", component("a")))
        given = RootAllocation(
            subcomponents={"mid": FreeAllocation(subcomponents={"typo": FixedAllocation(n_cores=2)})}
        )

        with pytest.raises(ValueError, match=re.escape("at root.mid: ['typo']. Valid names: ['a']")):
            resolve_root_strategy(comp, given, 16)

    def test_fractions_are_resolved_against_the_budget(self) -> None:
        # The tree the enumerator receives never holds a fraction: this is the one place
        # that knows both the strategy and the budget its shares are of.
        comp = component("r", component("a"), component("b"))
        given = RootAllocation(
            subcomponents={
                "a": FixedAllocation(core_fraction=0.25),
                "b": FreeAllocation(min_core_fraction=0.5, max_core_fraction=0.75),
            }
        )

        resolved = resolve_root_strategy(comp, given, 400)

        assert resolved.subcomponents["a"] == FixedAllocation(n_cores=100)
        assert resolved.subcomponents["b"] == FreeAllocation(min_cores=200, max_cores=300)

    def test_the_same_tree_resolves_differently_on_a_different_budget(self) -> None:
        # The point of the whole feature: one strategy, every total of a scaling study.
        comp = component("r", component("a"))
        given = RootAllocation(subcomponents={"a": FixedAllocation(core_fraction=0.5)})

        assert resolve_root_strategy(comp, given, 400).subcomponents["a"].n_cores == 200
        assert resolve_root_strategy(comp, given, 4000).subcomponents["a"].n_cores == 2000

    def test_the_name_check_runs_before_the_fractions_are_resolved(self) -> None:
        # A typo in a component name is the more useful thing to hear about, and resolving
        # first would report the arithmetic of a tree that was never going to be used.
        comp = component("r", component("a"))
        given = RootAllocation(subcomponents={"typo": FreeAllocation(min_core_fraction=0.9, max_cores=2)})
        with pytest.raises(ValueError, match="unknown component names"):
            resolve_root_strategy(comp, given, 400)


# ---------------------------------------------------------------------------
# The scheduling protocol
# ---------------------------------------------------------------------------


class TestSchedulingProtocol:
    """The scheduler is mode-agnostic: it reads ``_phase`` and the three protocol hooks."""

    def test_phases_are_served_in_order_regardless_of_position(self) -> None:
        # Declaration order is free, weighted, fixed; the schedule is still fixed,
        # weighted, free.
        strategy = FreeAllocation(
            subcomponents={
                "f": FreeAllocation(min_cores=1),
                "r": WeightedAllocation(weight=2),
                "x": FixedAllocation(n_cores=3),
            }
        )
        splits = _splits(strategy, ("f", "r", "x"), 9)
        # "x" is pinned at 3 wherever it sits, and every split respects the budget.
        assert all(split[2] == 3 for split in splits)
        assert all(sum(split) <= 9 for split in splits)
        assert (1, 2, 3) in splits

    def test_a_middle_phase_reserves_nothing_by_default(self) -> None:
        # Fixed, then weighted, then free: computing what fixed must leave behind calls
        # the base-class _reserved_cores for the weighted group, which reserves nothing.
        strategy = FreeAllocation(
            subcomponents={
                "x": FixedAllocation(n_cores=2),
                "r": WeightedAllocation(weight=1),
                "f": FreeAllocation(min_cores=1),
            }
        )
        splits = _splits(strategy, ("x", "r", "f"), 6)
        assert (2, 1, 1) in splits
        assert all(split[0] == 2 for split in splits)

    def test_a_mode_without_an_explanation_stays_quiet(self, caplog: pytest.LogCaptureFixture) -> None:
        # A free group that cannot fit yields nothing, and free mode offers no explanation,
        # so the scheduler logs nothing for it.
        strategy = FreeAllocation(subcomponents={"a": FreeAllocation(min_cores=99), "b": FreeAllocation()})
        with caplog.at_level(logging.DEBUG, logger="access.config.parallel_allocation_strategies"):
            assert _splits(strategy, ("a", "b"), 4) == []
        assert caplog.text == ""

    def test_a_mode_that_declares_no_phase_fails_by_name(self) -> None:
        @dataclasses.dataclass(frozen=True)
        class WeirdAllocation(AllocationStrategy):
            @classmethod
            def _iter_core_shares(cls, allocs, budget):  # type: ignore[no-untyped-def]
                yield (1,) * len(allocs)

        strategy = FreeAllocation(subcomponents={"a": WeirdAllocation(), "b": FreeAllocation()})
        with pytest.raises(AttributeError, match="WeirdAllocation"):
            _splits(strategy, ("a", "b"), 4)

    def test_a_new_mode_joins_the_schedule_without_touching_it(self) -> None:
        # The whole point of the protocol: declare a phase, implement one method.
        @dataclasses.dataclass(frozen=True)
        class HalfAllocation(AllocationStrategy):
            """Takes exactly half of what it is offered, rounded down."""

            _phase: typing.ClassVar[int] = 1

            @classmethod
            def _iter_core_shares(cls, allocs, budget):  # type: ignore[no-untyped-def]
                share = budget // 2 // len(allocs)
                if share >= 1:
                    yield (share,) * len(allocs)

        strategy = FreeAllocation(subcomponents={"h": HalfAllocation(), "f": FreeAllocation(min_cores=1)})
        splits = _splits(strategy, ("h", "f"), 10)
        # HalfAllocation is phase 1, so it is served before the free sibling: (10-1)//2 = 4.
        assert splits == [(4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6)]
