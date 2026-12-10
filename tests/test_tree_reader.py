# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for reading a parse tree into the entries it holds.

No grammar is compiled. The reader's only package collaborator is the context, which it asks
one thing -- how to normalise a key -- and every input it takes is a tree, built here
directly.

That is what makes the error paths reachable. Each one is a shape a grammar can produce and
the reader cannot use: an entry aliased to the wrong category, a ``key`` rule whose first
child is not a terminal. Through a real parser each needs a grammar contrived to be wrong;
here each is three lines.
"""

from dataclasses import replace

import pytest
from conftest import FakeContext, entry_node, key_node, value_node, ws_node
from lark import Token, Tree

from access.config.tree_reader import (
    EntryReader,
    EntryRef,
    element_values,
    entry_value,
    read_entries,
)


def container(*entries: Tree) -> Tree:
    """Return a start node holding *entries*."""
    return Tree("start", list(entries))


class TestEntryValue:
    """Turning a reference into the Python value it stands for."""

    def test_a_scalar(self) -> None:
        """Test the single-value case, read through the handler its rule names."""
        node = entry_node("key_value", "a", value_node("integer", "42"))
        assert entry_value(EntryRef("key_value", (node,), (node.children[1],))) == 42

    def test_a_list(self) -> None:
        """Test that a list comes back in the order written, each element converted."""
        values = (value_node("integer", "1"), value_node("float", "2.5"))
        node = entry_node("key_list", "a", *values)

        assert entry_value(EntryRef("key_list", (node,), values)) == [1, 2.5]

    def test_a_valueless_entry(self) -> None:
        """Test that ``key_null`` reads as ``None``, having no value node at all."""
        assert entry_value(EntryRef("key_null", (entry_node("key_null", "a"),))) is None


class TestReadEntries:
    """Collecting one reference per key below a container."""

    def test_reads_each_category(self) -> None:
        """Test that all four entry kinds are recognised and given the right shape."""
        block = Tree("block", [])
        refs = read_entries(
            container(
                entry_node("key_value", "a", value_node()),
                entry_node("key_list", "b", value_node(), value_node()),
                entry_node("key_block", "c", block),
                entry_node("key_null", "d"),
            ),
            FakeContext(),
        )

        assert [ref.category for ref in refs.values()] == ["key_value", "key_list", "key_block", "key_null"]
        assert list(refs) == ["a", "b", "c", "d"]
        assert refs["c"].block_node is block

    def test_records_the_nodes_an_edit_will_need(self) -> None:
        """Test that a reference names both the whole entry and the values inside it.

        Deletion unlinks the entry node; assignment writes into the value nodes.
        """
        value = value_node("integer", "1")
        entry = entry_node("key_value", "a", value)

        ref = read_entries(container(entry), FakeContext())["a"]

        assert ref.entry_nodes == (entry,)
        assert ref.value_nodes == (value,)
        assert ref.block_node is None

    def test_ignores_whitespace_and_punctuation_among_the_children(self) -> None:
        """Test that only value-type rules count as values, whatever else is there."""
        value = value_node()
        entry = Tree("key_value", [ws_node(), key_node("a"), ws_node(), Tree("equal", []), value])

        assert read_entries(container(entry), FakeContext())["a"].value_nodes == (value,)

    def test_does_not_descend_into_a_block(self) -> None:
        """Test that the entries of a block belong to it, read separately when opened.

        Re-reading nested entries would detach any block handed out earlier from the dict.
        """
        inner = entry_node("key_value", "inner", value_node())
        outer = entry_node("key_block", "blk", Tree("block", [inner]))

        assert list(read_entries(container(outer), FakeContext())) == ["blk"]
        assert list(read_entries(Tree("block", [inner]), FakeContext())) == ["inner"]

    def test_a_later_key_replaces_an_earlier_one(self) -> None:
        """Test the duplicate-key case, where the last entry in the file is the one kept."""
        first, second = value_node("integer", "1"), value_node("integer", "2")
        refs = read_entries(
            container(entry_node("key_value", "a", first), entry_node("key_value", "a", second)),
            FakeContext(),
        )

        assert refs["a"].value_nodes == (second,)

    def test_but_every_entry_that_wrote_the_key_is_remembered(self) -> None:
        """Test that a key assigned twice records both entries, in the order written.

        Only the last value reaches the configuration, but deletion must take both lines.
        """
        early = entry_node("key_value", "a", value_node("integer", "1"))
        late = entry_node("key_value", "a", value_node("integer", "2"))

        refs = read_entries(container(early, late), FakeContext())

        assert refs["a"].entry_nodes == (early, late)

    def test_entries_of_different_categories_accumulate_too(self) -> None:
        """Test that the record spans categories, since the last assignment sets the shape.

        A scalar then a list reads as the list, and both entries still have to go.
        """
        scalar = entry_node("key_value", "a", value_node())
        listed = entry_node("key_list", "a", value_node(), value_node())

        refs = read_entries(container(scalar, listed), FakeContext())

        assert refs["a"].category == "key_list"
        assert refs["a"].entry_nodes == (scalar, listed)

    def test_an_empty_container_reads_as_no_entries(self) -> None:
        """Test the block that was empty in the file, and the file that is only comments."""
        assert read_entries(Tree("block", []), FakeContext()) == {}


class TestBlocksWrittenMoreThanOnce:
    """A key naming several blocks, as a derived type spread over lines does."""

    def test_two_blocks_under_one_key_are_merged(self) -> None:
        """Test that both contribute their entries rather than the last one winning.

        The merged node views the real children: an edit through it reaches the tree.
        """
        first = Tree("block", [entry_node("key_value", "b", value_node())])
        second = Tree("block", [entry_node("key_value", "c", value_node())])
        entries = (entry_node("key_block", "a", first), entry_node("key_block", "a", second))

        refs = read_entries(container(*entries), FakeContext())

        assert list(refs) == ["a"]
        assert refs["a"].block_node.data == "block"
        assert refs["a"].block_node.children == [*first.children, *second.children]
        assert refs["a"].block_node.children[0] is first.children[0]
        assert len(first.children) == 1
        assert refs["a"].entry_nodes == entries

    def test_a_merged_block_cannot_be_added_to(self) -> None:
        """Test that a node the parse tree does not contain is marked unaddable.

        Splicing into it would change nothing that gets written out.
        """
        first = entry_node("key_block", "a", Tree("block", []))
        second = entry_node("key_block", "a", Tree("block", []))

        assert read_entries(container(first), FakeContext())["a"].addable
        assert not read_entries(container(first, second), FakeContext())["a"].addable

    def test_block_node_reads_the_first_of_several(self) -> None:
        """Test the convenience view, for the callers that only ever have one block."""
        body = Tree("block", [])
        refs = read_entries(container(entry_node("key_block", "a", body)), FakeContext())

        assert refs["a"].block_node is body
        assert EntryRef("key_value", ()).block_node is None


class TestElidedElements:
    """A list position written as nothing between two separators."""

    def test_a_skipped_position_backs_no_node(self) -> None:
        """Test that an ``elided`` child becomes an absent node, and so a null value.

        The shape a position no indexed entry wrote has: it reads as ``None``, unwritable.
        """
        first, second = value_node("integer", "1"), value_node("integer", "3")
        node = entry_node("key_list", "v", first, Tree("elided", []), second)

        refs = read_entries(container(node), FakeContext())

        assert refs["v"].value_nodes == (first, None, second)
        assert entry_value(refs["v"]) == [1, None, 3]

    def test_an_entry_of_nothing_but_skipped_positions_is_a_list_of_nulls(self) -> None:
        """Test that a list of only skipped positions reads as that many nulls.

        The Fortran ``v = , ,`` is two of them, as f90nml reads it.
        """
        node = entry_node("key_list", "v", Tree("elided", []), Tree("elided", []))

        refs = read_entries(container(node), FakeContext())

        assert refs["v"].value_nodes == (None, None)
        assert entry_value(refs["v"]) == [None, None]


class TestRepeatedBlocksKeptApart:
    """A format that reads a block written twice as two records rather than one merge."""

    @staticmethod
    def separate() -> FakeContext:
        """Return a context whose primary block rule keeps its repetitions apart."""
        return FakeContext(repeated_blocks="separate")

    def test_each_occurrence_is_kept(self) -> None:
        """Test that both bodies are recorded, in the order the file writes them."""
        first_body = Tree("block", [entry_node("key_value", "b", value_node())])
        second_body = Tree("block", [entry_node("key_value", "c", value_node())])
        first = entry_node("key_block", "a", first_body)
        second = entry_node("key_block", "a", second_body)

        refs = read_entries(container(first, second), self.separate())

        assert refs["a"].block_nodes == (first_body, second_body)
        assert refs["a"].entry_nodes == (first, second)

    def test_every_occurrence_stays_addable(self) -> None:
        """Test that a kept occurrence is a real node in the tree, so it has a body.

        A merged block's node is not in the parse tree, so a splice into it changes nothing.
        """
        first = entry_node("key_block", "a", Tree("block", []))
        second = entry_node("key_block", "a", Tree("block", []))

        assert read_entries(container(first, second), self.separate())["a"].addable

    def test_a_secondary_block_rule_merges_whatever_the_policy(self) -> None:
        """Test that only the primary block rule repeats as records.

        A derived type spells a component per line: two are two writings of one key.
        """
        first = entry_node("key_block", "a", Tree("dtype_body", [entry_node("key_value", "b", value_node())]))
        second = entry_node("key_block", "a", Tree("dtype_body", [entry_node("key_value", "c", value_node())]))
        ctx = FakeContext(block_rules=("block", "dtype_body"), repeated_blocks="separate")

        refs = read_entries(container(first, second), ctx)

        assert len(refs["a"].block_nodes) == 1
        assert len(refs["a"].block_node.children) == 2
        assert not refs["a"].addable

    def test_a_secondary_block_rule_cannot_be_added_to(self) -> None:
        """Test that only the format's primary block rule accepts a new entry.

        Only it is a Lark start symbol, so only it can have a synthesised entry parsed in.
        """
        entry = entry_node("key_block", "a", Tree("dtype_body", []))
        ctx = FakeContext(block_rules=("block", "dtype_body"))

        assert not read_entries(container(entry), ctx)["a"].addable

    def test_a_key_both_assigned_and_used_as_a_block_is_refused(self) -> None:
        """Test that the two cannot be merged, since that would discard the value.

        A block built around a value node drops the value with no error.
        """
        scalar = entry_node("key_value", "a", value_node())
        block = entry_node("key_block", "a", Tree("block", []))

        with pytest.raises(ValueError, match="assigned a value and used as a block"):
            read_entries(container(scalar, block), FakeContext())


class TestKeysReadFromTheirFirstEntry:
    """A format reading the first entry of a key written more than once, as ESMF does."""

    FIRST = FakeContext(repeated_keys="first")

    @pytest.mark.parametrize(
        "later",
        [
            pytest.param(lambda: entry_node("key_value", "a", value_node("integer", "4")), id="value"),
            pytest.param(lambda: entry_node("key_list", "a", value_node(), value_node()), id="shorter-list"),
            pytest.param(lambda: entry_node("key_null", "a"), id="null"),
            pytest.param(lambda: indexed("key_value", "a", "2", value_node()), id="indexed"),
        ],
    )
    def test_a_later_entry_leaves_the_first_as_it_is(self, later) -> None:
        """Test that the first entry's reference stands, and the later entry is listed.

        A shorter list is not laid over the first, as it is where the last entry is read.
        """
        first = entry_node("key_list", "a", value_node("integer", "1"), value_node("integer", "2"), value_node())
        alone = read_entries(container(first), self.FIRST)["a"]
        entry = later()

        refs = read_entries(container(first, entry), self.FIRST)

        assert refs["a"] == replace(alone, entry_nodes=(first, entry))

    def test_the_components_of_a_chain_still_merge(self) -> None:
        """Test that a block a secondary rule holds merges, as where the last is read.

        A derived type spells one block over several entries: ``t%b`` and ``t%c`` are one.
        """
        first = entry_node("key_block", "a", Tree("dtype_body", [entry_node("key_value", "b", value_node())]))
        second = entry_node("key_block", "a", Tree("dtype_body", [entry_node("key_value", "c", value_node())]))
        ctx = FakeContext(block_rules=("block", "dtype_body"), repeated_keys="first")

        refs = read_entries(container(first, second), ctx)

        assert len(refs["a"].block_node.children) == 2
        assert refs["a"].entry_nodes == (first, second)

    @pytest.mark.parametrize("repeated_blocks", ["merge", "separate"])
    def test_a_block_written_twice_is_the_first_alone(self, repeated_blocks: str) -> None:
        """Test that only the first block is read, and that it stays addable.

        So it is whether ``repeated_blocks`` merges the blocks or keeps them apart.
        """
        first_body = Tree("block", [entry_node("key_value", "b", value_node())])
        first = entry_node("key_block", "a", first_body)
        second = entry_node("key_block", "a", Tree("block", [entry_node("key_value", "c", value_node())]))
        ctx = FakeContext(repeated_blocks=repeated_blocks, repeated_keys="first")

        refs = read_entries(container(first, second), ctx)

        assert refs["a"].block_node is first_body
        assert len(refs["a"].block_nodes) == 1
        assert refs["a"].addable
        assert refs["a"].entry_nodes == (first, second)


def indexed(category: str, key: str, spec: str, *children: Tree) -> Tree:
    """Return an entry node carrying an array qualifier, the ``(3)`` of ``v(3) = 1``."""
    return Tree(category, [key_node(key), Tree("index", [Token("INDEX", spec)]), *children])


def repeat(count: int, inner: Tree | None = None) -> Tree:
    """Return a repeat node: ``n*v``, or ``n*`` when nothing is repeated."""
    children: list[Tree | Token] = [Token("REPEAT_COUNT", f"{count}*")]
    if inner is not None:
        children.append(inner)
    return Tree("repeat", children)


def record(key: str = "r", control: str = "a=1") -> Tree:
    """Return an entry writing one record under *key*: a name and a control."""
    return entry_node("key_value", key, value_node("named_assignments", f'"fixed", "{control}"'))


class TestRecords:
    """Entries each writing one record of a list, as an FMS field table writes a method."""

    def test_records_of_one_key_are_one_list_in_file_order(self) -> None:
        """Test that every entry of the key adds its record, rather than replacing it."""
        first, other, second = record(control="a=1"), entry_node("key_value", "x", value_node()), record(control="a=2")

        refs = read_entries(container(first, other, second), FakeContext())

        ref = refs["r"]
        assert (ref.category, ref.collected) == ("key_list", True)
        assert ref.entry_nodes == (first, second)
        assert entry_value(ref) == [{"value": "fixed", "a": 1}, {"value": "fixed", "a": 2}]

    def test_one_record_is_a_list_of_one(self) -> None:
        """Test that the value has the same shape however many records the file writes."""
        assert entry_value(read_entries(container(record()), FakeContext())["r"]) == [{"value": "fixed", "a": 1}]

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param(entry_node("key_value", "r", value_node()), id="value"),
            pytest.param(entry_node("key_list", "r", value_node(), value_node()), id="list"),
            pytest.param(entry_node("key_null", "r"), id="null"),
        ],
    )
    def test_a_key_written_both_as_records_and_otherwise_is_refused(self, other) -> None:
        """Test both orders: neither the records nor the other entry can be dropped."""
        for entries in ((record(), other), (other, record())):
            with pytest.raises(ValueError, match="both as records and otherwise"):
                read_entries(container(*entries), FakeContext())


class TestElementValues:
    """One value per element, from the node backing each."""

    def test_a_repeat_expands_once_however_often_it_appears(self) -> None:
        """Test that a run written once is read once, not once per element it covers."""
        node = repeat(3, value_node("integer", "1"))

        assert element_values([node, node, node]) == [1, 1, 1]

    def test_a_hole_is_a_null(self) -> None:
        """Test the array position no entry wrote, which has no node behind it."""
        assert element_values([value_node(text="1"), None, value_node(text="3")]) == [1, None, 3]


class TestGatheringAnIndexedArray:
    """Several indexed entries making up one array."""

    def test_two_entries_become_one_list(self) -> None:
        """Test the case the whole feature exists for: ``v(1) = 1`` beside ``v(2) = 2``."""
        first = indexed("key_value", "v", "1", value_node(text="1"))
        second = indexed("key_value", "v", "2", value_node(text="2"))

        refs = read_entries(container(first, second), FakeContext())

        assert list(refs) == ["v"]
        assert refs["v"].category == "key_list"
        assert entry_value(refs["v"]) == [1, 2]
        # Deleting the key has to take both lines with it.
        assert refs["v"].entry_nodes == (first, second)

    def test_the_lines_need_not_be_in_order(self) -> None:
        """Test that position comes from the qualifier, not from where the line sits."""
        later = indexed("key_value", "v", "2", value_node(text="2"))
        earlier = indexed("key_value", "v", "1", value_node(text="1"))

        refs = read_entries(container(later, earlier), FakeContext())

        assert entry_value(refs["v"]) == [1, 2]

    def test_a_position_no_entry_wrote_reads_as_null(self) -> None:
        """Test the gap a sparse set of indices leaves."""
        refs = read_entries(
            container(
                indexed("key_value", "v", "1", value_node(text="1")),
                indexed("key_value", "v", "3", value_node(text="3")),
            ),
            FakeContext(),
        )

        assert entry_value(refs["v"]) == [1, None, 3]
        assert refs["v"].value_nodes[1] is None

    def test_a_qualifier_says_where_the_values_begin(self) -> None:
        """Test that ``v(3) = 1, 2, 3`` fills three positions from the third."""
        entry = indexed("key_list", "v", "3", value_node(text="1"), value_node(text="2"), value_node(text="3"))

        refs = read_entries(container(entry), FakeContext())

        assert entry_value(refs["v"]) == [1, 2, 3]

    def test_an_unqualified_entry_joins_the_same_array(self) -> None:
        """Test that a plain assignment beside indexed ones starts at position one."""
        refs = read_entries(
            container(
                indexed("key_value", "v", "2", value_node(text="2")),
                entry_node("key_value", "v", value_node(text="1")),
            ),
            FakeContext(),
        )

        assert entry_value(refs["v"]) == [1, 2]

    def test_an_unqualified_entry_first_is_seeded_into_the_array(self) -> None:
        """Test the other order: the values already read take their positions first."""
        refs = read_entries(
            container(
                entry_node("key_list", "v", value_node(text="1"), value_node(text="2")),
                indexed("key_value", "v", "3", value_node(text="3")),
            ),
            FakeContext(),
        )

        assert entry_value(refs["v"]) == [1, 2, 3]

    def test_a_valueless_entry_sets_one_position(self) -> None:
        """Test that ``v(1) =`` beside ``v(2) = 3`` is ``[None, 3]``, not a bare null.

        Storing the null as the whole value would discard the 3.
        """
        refs = read_entries(
            container(
                indexed("key_value", "v", "2", value_node(text="3")),
                indexed("key_null", "v", "1"),
            ),
            FakeContext(),
        )

        assert entry_value(refs["v"]) == [None, 3]

    def test_a_valueless_entry_joins_an_array_already_started(self) -> None:
        """Test the unqualified valueless assignment to a key written with indices."""
        refs = read_entries(
            container(
                indexed("key_value", "v", "2", value_node(text="3")),
                entry_node("key_null", "v"),
            ),
            FakeContext(),
        )

        assert entry_value(refs["v"]) == [None, 3]

    def test_a_valueless_entry_read_first_becomes_position_one(self) -> None:
        """Test ``v =`` followed by ``v(2) = 3``, where the null is seeded into the array.

        The valueless entry takes its position before the indexed one is placed beside it.
        """
        refs = read_entries(
            container(
                entry_node("key_null", "v"),
                indexed("key_value", "v", "2", value_node(text="3")),
            ),
            FakeContext(),
        )

        assert entry_value(refs["v"]) == [None, 3]

    def test_a_repeat_spread_across_positions_is_not_multiplied(self) -> None:
        """Test the case that makes a gathered array carry its own values.

        A repeat backing positions 1 and 3, with another value at 2, would read as five.
        """
        run = repeat(2, value_node("integer", "1"))
        # One repeat child covering two elements, as "v(1:3:2) = 2*1" parses.
        strided = indexed("key_value", "v", "1:3:2", run)
        middle = indexed("key_value", "v", "2", value_node(text="7"))

        refs = read_entries(container(strided, middle), FakeContext())

        assert entry_value(refs["v"]) == [1, 7, 1]


def skipped() -> Tree:
    """Return the node a list position written as nothing between two separators is."""
    return Tree("elided", [])


class TestNullsKeepingAValue:
    """A null after an earlier entry of its key, where nulls keep values, as in Fortran."""

    KEEP = FakeContext(null_values="keep")

    @pytest.mark.parametrize(
        ("count", "later"),
        [
            pytest.param(1, lambda: entry_node("key_null", "v"), id="scalar-valueless"),
            pytest.param(1, lambda: entry_node("key_value", "v", repeat(1)), id="scalar-null-repeat"),
            pytest.param(3, lambda: entry_node("key_null", "v"), id="list-valueless"),
            pytest.param(3, lambda: entry_node("key_list", "v", skipped(), skipped()), id="list-skipped"),
            pytest.param(3, lambda: entry_node("key_value", "v", repeat(3)), id="list-null-repeat"),
        ],
    )
    def test_nothing_but_nulls_leaves_the_key_as_it_was(self, count: int, later) -> None:
        """Test that the key keeps its reference, a scalar's included, and gains the entry.

        ``x = 1`` then ``x =`` is the scalar 1, edited through the 1; deleting the key has
        to take both lines.
        """
        values = [value_node(text=str(number)) for number in range(1, count + 1)]
        earlier = entry_node("key_value" if count == 1 else "key_list", "v", *values)
        null = later()

        ref = read_entries(container(earlier, null), self.KEEP)["v"]

        assert ref == replace(read_entries(container(earlier), self.KEEP)["v"], entry_nodes=(earlier, null))
        assert ref.value_nodes == tuple(values)

    def test_a_null_leaves_its_position_and_the_node_behind_it(self) -> None:
        """Test ``v = 1, 2, 3`` then ``v = 4, , 6``, which is ``[4, 2, 6]``.

        The 2 is edited through the node of the first entry, which is what writes it.
        """
        one, two, three, four, six = (value_node(text=text) for text in "12346")
        earlier = entry_node("key_list", "v", one, two, three)
        later = entry_node("key_list", "v", four, skipped(), six)

        ref = read_entries(container(earlier, later), self.KEEP)["v"]

        assert entry_value(ref) == [4, 2, 6]
        assert ref.value_nodes == (four, two, six)
        assert ref.entry_nodes == (earlier, later)

    @pytest.mark.parametrize(
        ("later", "expected"),
        [
            pytest.param(lambda: entry_node("key_value", "v", repeat(3)), [1, 2, None], id="null-repeat"),
            pytest.param(
                lambda: entry_node("key_list", "v", skipped(), skipped(), value_node(text="3")),
                [1, 2, 3],
                id="nulls-before-a-value",
            ),
        ],
    )
    def test_only_the_positions_an_earlier_entry_wrote_are_kept(self, later, expected) -> None:
        """Test a later entry longer than the earlier: a null past it keeps nothing."""
        earlier = entry_node("key_list", "v", value_node(text="1"), value_node(text="2"))

        assert entry_value(read_entries(container(earlier, later()), self.KEEP)["v"]) == expected

    @pytest.mark.parametrize("count", [2, 3], ids=["as-long-before-the-null", "longer-before-the-null"])
    def test_a_null_past_what_the_key_holds_leaves_nothing(self, count: int) -> None:
        """Test ``v = 1, 2`` then ``v = 3, 4, ,``: the later entry is read on its own.

        Gathering it would make ``rename`` refuse a key it can rename.
        """
        earlier = entry_node("key_list", "v", value_node(text="1"), value_node(text="2"))
        later = entry_node("key_list", "v", *(value_node(text=str(n)) for n in range(3, 3 + count)), skipped())

        ref = read_entries(container(earlier, later), self.KEEP)["v"]

        assert ref == replace(read_entries(container(later), self.KEEP)["v"], entry_nodes=(earlier, later))
        assert ref.values is None

    def test_a_qualified_null_leaves_its_position(self) -> None:
        """Test ``v(1) = 1``, ``v(2) = 2`` and then ``v(1) =``, which is ``[1, 2]``."""
        one, two = value_node(text="1"), value_node(text="2")
        refs = read_entries(
            container(
                indexed("key_value", "v", "1", one),
                indexed("key_value", "v", "2", two),
                indexed("key_null", "v", "1"),
            ),
            self.KEEP,
        )

        assert entry_value(refs["v"]) == [1, 2]
        assert refs["v"].value_nodes == (one, two)

    def test_a_repeat_left_standing_at_one_position_is_read_once(self) -> None:
        """Test ``v = 3*1`` then ``v = 5, , 6``, where the repeat backs the middle only."""
        run = repeat(3, value_node("integer", "1"))
        later = entry_node("key_list", "v", value_node(text="5"), skipped(), value_node(text="6"))

        ref = read_entries(container(entry_node("key_value", "v", run), later), self.KEEP)["v"]

        assert entry_value(ref) == [5, 1, 6]
        assert ref.value_nodes[1] is run

    @pytest.mark.parametrize("earlier", [(), (entry_node("key_null", "v"),)], ids=["first", "after-a-null"])
    def test_a_null_over_no_value_is_read_as_written(self, earlier) -> None:
        """Test that a list with a null and no value before it to keep is not gathered."""
        later = entry_node("key_list", "v", value_node(text="1"), skipped())

        ref = read_entries(container(*earlier, later), self.KEEP)["v"]

        assert (ref.value_nodes[1], ref.values) == (None, None)

    def test_where_a_null_replaces_the_later_entry_wins(self) -> None:
        """Test the default, which every format but the Fortran namelist has.

        A valueless entry after a value is ``None``; a null position overwrites one.
        """
        refs = read_entries(
            container(
                entry_node("key_value", "x", value_node()),
                entry_node("key_null", "x"),
                entry_node("key_list", "v", value_node(), value_node(), value_node()),
                entry_node("key_list", "v", value_node(), skipped(), value_node()),
                indexed("key_value", "w", "1", value_node()),
                indexed("key_null", "w", "1"),
            ),
            FakeContext(),
        )

        assert refs["x"].category == "key_null"
        assert (refs["v"].value_nodes[1], refs["v"].values) == (None, None)
        assert entry_value(refs["w"]) == [None]


class TestQualifiersLeftInTheKey:
    """The three shapes not gathered, which keep their text in the key instead."""

    def test_a_multidimensional_index(self) -> None:
        """Test that ``a(1,1)`` and ``a(3,3)`` stay two keys rather than becoming one."""
        refs = read_entries(
            container(
                indexed("key_value", "a", "1,1", value_node(text="1")),
                indexed("key_value", "a", "3,3", value_node(text="2")),
            ),
            FakeContext(),
        )

        assert sorted(refs) == ["a(1,1)", "a(3,3)"]

    def test_an_index_on_a_derived_type(self) -> None:
        """Test that ``a(1)%b`` keeps its qualifier, so ``a(2)%b`` is a different key."""
        refs = read_entries(
            container(
                indexed("key_block", "a", "1", Tree("block", [])),
                indexed("key_block", "a", "2", Tree("block", [])),
            ),
            FakeContext(),
        )

        assert sorted(refs) == ["a(1)", "a(2)"]

    def test_a_valueless_entry_with_a_qualifier_it_cannot_model(self) -> None:
        """Test that the decorated key is used for a valueless assignment too."""
        refs = read_entries(container(indexed("key_null", "a", "1,1")), FakeContext())

        assert list(refs) == ["a(1,1)"]
        assert refs["a(1,1)"].category == "key_null"


class TestKeyNormalisation:
    """The one thing the reader asks of its context."""

    def test_a_case_sensitive_format_keeps_the_spelling(self) -> None:
        """Test the default, which is every format but the Fortran namelist."""
        entry = entry_node("key_value", "MixedCase", value_node())

        assert list(read_entries(container(entry), FakeContext())) == ["MixedCase"]

    def test_a_case_insensitive_format_normalises(self) -> None:
        """Test the namelist, where two spellings of a key have to be one entry."""
        entry = entry_node("key_value", "MixedCase", value_node())

        assert list(read_entries(container(entry), FakeContext(key_case="upper"))) == ["MIXEDCASE"]

    def test_two_spellings_become_one_entry(self) -> None:
        """Test the consequence: a file naming a key twice in different case has it once."""
        refs = read_entries(
            container(
                entry_node("key_value", "dt", value_node("integer", "1")),
                entry_node("key_value", "DT", value_node("integer", "2")),
            ),
            FakeContext(key_case="upper"),
        )

        assert list(refs) == ["DT"]


class TestRejectedShapes:
    """Trees a grammar can produce and the reader cannot use.

    Each is an aliasing mistake; reporting it turns a silent misreading into a failed parse.
    """

    def test_a_key_value_holding_more_than_one_value(self) -> None:
        """Test the rule that should have been aliased ``key_list``."""
        entry = entry_node("key_value", "a", value_node(), value_node())

        with pytest.raises(ValueError, match="More than one value"):
            read_entries(container(entry), FakeContext())

    def test_a_key_value_holding_no_value(self) -> None:
        """Test the rule that should have been aliased ``key_null``."""
        with pytest.raises(ValueError, match="No values found"):
            read_entries(container(entry_node("key_value", "a")), FakeContext())

    def test_a_key_list_holding_no_value(self) -> None:
        """Test the same check on the list callback, which shares the helper."""
        with pytest.raises(ValueError, match="No values found"):
            read_entries(container(entry_node("key_list", "a")), FakeContext())

    def test_an_entry_with_no_key_rule(self) -> None:
        """Test the rule matching a value with nothing naming it."""
        with pytest.raises(ValueError, match="No 'key' rule nodes found"):
            read_entries(container(Tree("key_value", [value_node()])), FakeContext())

    def test_a_key_rule_whose_first_child_is_not_a_terminal(self) -> None:
        """Test the contract that the key text is a ``Token``, not a nested rule."""
        entry = Tree("key_value", [Tree("key", [Tree("integer", [])]), value_node()])

        with pytest.raises(TypeError, match="No key found"):
            read_entries(container(entry), FakeContext())

    def test_a_block_entry_whose_body_is_not_a_block_node(self) -> None:
        """Test that an unrecognised body is skipped rather than misread.

        A grammar aliasing the body shows up as a missing key, since no ``block`` is found.
        """
        entry = entry_node("key_block", "blk", Tree("body", []))

        assert read_entries(container(entry), FakeContext()) == {}

    def test_the_first_key_rule_is_the_entry_own(self) -> None:
        """Test that an entry holding a nested key takes the outer one.

        A ``key_block`` has its contents' keys below it; the first in order is its own.
        """
        inner = entry_node("key_value", "inner", value_node())
        entry = entry_node("key_block", "outer", Tree("block", [inner]))

        assert list(read_entries(container(entry), FakeContext())) == ["outer"]


def test_the_reader_can_be_reused() -> None:
    """Test that one reader reads two containers without carrying entries between them."""
    reader = EntryReader(FakeContext())

    first = reader.read(container(entry_node("key_value", "a", value_node())))
    second = reader.read(container(entry_node("key_value", "b", value_node())))

    assert list(first) == ["a"]
    assert list(second) == ["b"]


def test_a_token_child_of_the_container_is_skipped() -> None:
    """Test that a bare terminal among the container's children is not visited as a rule."""
    entry = entry_node("key_value", "a", value_node())

    assert list(read_entries(Tree("start", [Token("NEWLINE", "\n"), entry]), FakeContext())) == ["a"]
