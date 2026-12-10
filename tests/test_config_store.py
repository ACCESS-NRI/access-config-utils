# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the parse tree behind one configuration.

The package functions the store calls are faked, so each of its five operations can be
checked for what it does and what it delegates. Two things stay real: the ``Reconstructor``,
because writing text back out is lark's job and standing in for it would test nothing, and
the parse trees, which come from a small grammar for the same reason.

The store is the only place that knows a tree is involved at all, so this is where the
delegation is worth pinning: which style an addition is given, and which node a removal
unlinks.
"""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import entry_node, value_node
from lark import Tree
from lark.exceptions import UnexpectedInput

from access.config import config_store
from access.config.config_store import ConfigStore
from access.config.entry_style import EntryStyle
from access.config.grammar_compiled import ParseContext, compile_grammar
from access.config.grammar_values import UnsupportedEntryError
from access.config.tree_navigation import AddParent
from access.config.tree_reader import EntryRef, entry_value

GRAMMAR = """
    start: line*
    ?line: scalar | listed | blk | chained | record | empty_line
    scalar: ws* key ws* "=" ws* value line_end -> key_value
    listed: ws* key ws* "=" ws* value (ws* "," ws* value)+ line_end -> key_list
    blk: key "<" line_end block ">" line_end -> key_block
    block: (scalar | listed | empty_line)*
    // A block written one component per line, as a Fortran derived type is: "a%b = 1".
    chained: ws* key "%" link -> key_block
    link: component | chained
    component: key ws* "=" ws* value line_end -> key_value
    // One record of a list, each written by an entry of its own: r: "name", "a=1".
    record: ws* key colon ws* named_assignments line_end -> key_value
    colon: ws* ":"
    ?value: integer | string | path
    empty_line: line_end
    line_end: ws* NEWLINE

    %import config.key
    %import config.integer
    %import config.string
    %import config.path
    %import config.named_assignments
    %import config.ws
    %import config.NEWLINE
"""


@pytest.fixture(scope="module")
def ctx() -> ParseContext:
    """Return a context over the grammar above, with a real reconstructor."""
    return ParseContext(compile_grammar(GRAMMAR), {})


@pytest.fixture(scope="module")
def chain_ctx() -> ParseContext:
    """Return a context reading ``link`` as a block too, with keys that ignore case."""
    return ParseContext(compile_grammar(GRAMMAR), {}, ("block", "link"), key_case="upper")


@pytest.fixture
def store(ctx) -> ConfigStore:
    """Return a store over a parsed two-entry file."""
    tree = ctx.lark.parse("a = 1\nb = 2\n", start="start")
    AddParent().visit(tree)
    return ConfigStore(tree, ctx)


class TestReading:
    """What a store knows about its container as soon as it is built."""

    def test_reads_the_entries_on_construction(self, store) -> None:
        """Test that the references are collected once, not on demand."""
        assert list(store.refs) == ["a", "b"]
        assert store.refs["a"].category == "key_value"

    def test_starts_with_no_inherited_style(self, store) -> None:
        """Test that only a block created this session is given one."""
        assert store.fallback_style == EntryStyle()

    def test_a_block_gets_a_store_of_its_own(self, ctx) -> None:
        """Test that the contents of a block are a container in their own right."""
        tree = ctx.lark.parse("blk<\n  x = 1\n>\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)

        child = store.child(store.refs["blk"])

        assert child.tree is store.refs["blk"].block_node
        assert list(child.refs) == ["x"]
        assert child.ctx is store.ctx


class TestReplace:
    """Writing a new value into an entry that already exists."""

    def test_a_scalar(self, store) -> None:
        """Test the ordinary edit."""
        store.replace("a", 42)

        assert store.render() == "a = 42\nb = 2"

    def test_a_whole_list(self, ctx) -> None:
        """Test that every element is rewritten in place."""
        tree = ctx.lark.parse("a = 1, 2\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)

        store.replace("a", [7, 8])

        assert store.render() == "a = 7, 8"

    def test_refuses_a_list_for_a_scalar(self, store) -> None:
        """Test that the category is fixed by the parse."""
        with pytest.raises(TypeError, match="change the type"):
            store.replace("a", [1, 2])

    def test_refuses_a_scalar_for_a_list(self, ctx) -> None:
        """Test the same check the other way round."""
        tree = ctx.lark.parse("a = 1, 2\n", start="start")
        AddParent().visit(tree)

        with pytest.raises(TypeError, match="change the type"):
            ConfigStore(tree, ctx).replace("a", 1)

    @pytest.mark.parametrize(
        ("value", "written"),
        [([1, 2, 3], "a = 1, 2, 3"), ([2, 9, 1], "a = 2, 9, 1"), ([1, 2, 3, 4], "a = 1, 2, 3, 4")],
    )
    def test_a_list_of_a_different_length_is_resized(self, ctx, value, written) -> None:
        """Test that a list grows or shrinks around the elements that stay."""
        tree = ctx.lark.parse("a = 1, 2\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)

        store.replace("a", value)

        assert store.render() == written
        assert len(store.refs["a"].value_nodes) == len(value)

    def test_resizing_an_entry_that_is_not_a_list(self, store) -> None:
        """Test that only a list has a length to change."""
        with pytest.raises(TypeError, match="change the type"):
            store.replace("a", [1, 2], [0, None])


class TestReadingBackInPlace:
    """A value written in place is first written in a copy of its line, and read back."""

    @staticmethod
    def store_of(ctx: ParseContext, text: str) -> ConfigStore:
        """Return a store over *text*."""
        tree = ctx.lark.parse(text, start="start")
        AddParent().visit(tree)
        return ConfigStore(tree, ctx)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(Path("1"), id="another-value"),
            pytest.param(Path("1, 2"), id="a-list"),
            pytest.param(Path("1\nb = 2"), id="another-key"),
            pytest.param(Path("a b"), id="no-parse"),
        ],
    )
    def test_refuses_text_that_reads_back_as_something_else(self, ctx, value) -> None:
        """Test that a path written bare where it reads otherwise is refused, unwritten."""
        store = self.store_of(ctx, "a = x.nc\n")

        with pytest.raises(UnsupportedEntryError, match="read back"):
            store.replace("a", value)

        assert store.render() == "a = x.nc"

    def test_writes_text_that_reads_back(self, ctx) -> None:
        """Test that a path that reads back as itself is written."""
        store = self.store_of(ctx, "a = x.nc\n")

        store.replace("a", Path("y.nc"))

        assert store.render() == "a = y.nc"

    def test_refuses_a_list_one_element_of_which_reads_back_otherwise(self, ctx) -> None:
        """Test that no element is written when one of them cannot be."""
        store = self.store_of(ctx, "a = x.nc, y.nc\n")

        with pytest.raises(UnsupportedEntryError):
            store.replace("a", [Path("z.nc"), Path("1")])

        assert store.render() == "a = x.nc, y.nc"

    def test_a_value_in_a_block_is_read_back_with_the_line_holding_the_block(self, chain_ctx) -> None:
        """Test a component of a chain, whose line is the entry for the whole chain."""
        store = self.store_of(chain_ctx, "a%b = x.nc\n")
        child = store.child(store.refs["A"])

        with pytest.raises(UnsupportedEntryError):
            child.replace("B", Path("1"))
        child.replace("B", Path("y.nc"))

        assert store.render() == "a%b = y.nc"

    def test_refuses_text_the_reader_refuses(self, ctx) -> None:
        """Test that text the reader refuses, a key both a value and a block, is refused."""
        store = self.store_of(ctx, "a = x.nc\n")

        with pytest.raises(UnsupportedEntryError):
            store.replace("a", Path("y\na<\n>"))

        assert store.render() == "a = x.nc"

    def test_refuses_text_that_makes_a_block_read_as_a_value(self, chain_ctx) -> None:
        """Test a chain whose key reads back as a value, told apart by its block nodes."""
        store = self.store_of(chain_ctx, "a%b = x.nc\n")
        child = store.child(store.refs["A"])

        with pytest.raises(UnsupportedEntryError):
            child.replace("B", Path("y.nc\na = 1"))

        assert store.render() == "a%b = x.nc"

    def test_a_position_with_no_node_is_left_out(self, ctx) -> None:
        """Test an array position the file never wrote, which has no line to read back."""
        store = self.store_of(ctx, "a = x.nc, y.nc\n")
        ref = store.refs["a"]
        store.refs["a"] = replace(ref, value_nodes=(ref.value_nodes[0], None), values=(Path("x.nc"), None))

        store.replace("a", [Path("z.nc"), None])

        assert store.render() == "a = z.nc, y.nc"

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            pytest.param("a = 1\nb = 2\n", "a = 1\n", id="a-key-more"),
            pytest.param("a = 1\n", "a = 1\nb = 2\n", id="a-key-fewer"),
            pytest.param("b = 2\na = 1\n", "a = 1\nb = 2\n", id="another-order"),
        ],
    )
    def test_readings_of_other_keys_are_not_alike(self, ctx, first, second) -> None:
        """Test that two readings have to hold the same keys, in order, to be alike.

        Every write found to read back with other keys changes a value too, so the
        comparison is asked directly.
        """
        readings = [config_store.read_entries(ctx.lark.parse(text, start="start"), ctx) for text in (first, second)]

        assert not config_store._reads_alike(*readings, ctx)

    def test_a_line_left_as_it_was_is_not_read_back(self, ctx) -> None:
        """Test that a value written over itself costs no parse."""
        store = self.store_of(ctx, "a = x.nc\n")

        with patch.object(ConfigStore, "_reads_back") as reads_back:
            store.replace("a", Path("x.nc"))

        reads_back.assert_not_called()
        assert store.render() == "a = x.nc"

    @pytest.mark.parametrize("value", [True, 2, 2.5, 1j, {"value": "f", "a": 1}, None], ids=type)
    def test_values_whose_text_cannot_read_otherwise_are_not_read_back(self, store, value) -> None:
        """Test that a number, a logical, a record or nothing is not even written in a copy.

        Written in a copy, none of them would fit the integer node, so each would raise.
        """
        with patch.object(ConfigStore, "_reads_back", return_value=False) as reads_back:
            store._check_in_place("a", value, store.refs["a"].value_nodes, [value])

        reads_back.assert_not_called()

    def test_a_list_holding_text_among_numbers_is_read_back(self, ctx) -> None:
        """Test that one value whose text can read otherwise makes a list read back."""
        store = self.store_of(ctx, "a = 1, x.nc\n")

        with pytest.raises(UnsupportedEntryError):
            store.replace("a", [2, Path("1")])

        assert store.render() == "a = 1, x.nc"

    def test_a_line_is_copied_once_for_all_its_values(self, ctx) -> None:
        """Test that a list on one line is copied once, not once per value."""
        store = self.store_of(ctx, "a = x.nc, y.nc, z.nc\n")

        with patch.object(config_store, "copy", wraps=config_store.copy) as copier:
            store.replace("a", [Path("u.nc"), Path("v.nc"), Path("w.nc")])

        assert copier.deepcopy.call_count == 1
        assert store.render() == "a = u.nc, v.nc, w.nc"


class TestAdd:
    """Handing an insertion the style it should follow, and recording what came back."""

    @pytest.fixture
    def spy(self) -> Iterator[tuple[list[dict], EntryRef]]:
        """Patch insertion, recording its arguments and returning a chosen reference."""
        calls: list[dict] = []
        node = entry_node("key_value", "z", value_node())
        ref = EntryRef("key_value", (node,), (node.children[1],))

        def fake_insert(container, ctx, raw_keys, value, style, index, category):
            calls.append({"container": container, "raw_keys": raw_keys, "value": value, "style": style})
            return ref

        with patch.object(config_store, "insert_entry", fake_insert):
            yield calls, ref

    def test_records_the_reference_it_is_given(self, store, spy) -> None:
        """Test that the new entry joins the store's own references."""
        _, ref = spy

        assert store.add_path(("z",), 3) is ref
        assert store.refs["z"] is ref

    def test_passes_the_container_and_the_key_as_written(self, store, spy) -> None:
        """Test that the key travels as the caller spelled it, for the text of the entry."""
        calls, _ = spy
        store.add_path(("z",), 3)

        assert calls[0]["container"] is store.tree
        assert calls[0]["raw_keys"] == ["z"]

    def test_offers_the_indent_of_the_entries_already_there(self, ctx, spy) -> None:
        """Test that a container with entries dictates how the new one is indented."""
        calls, _ = spy
        tree = ctx.lark.parse("  a = 1\n    b = 2\n", start="start")
        AddParent().visit(tree)

        ConfigStore(tree, ctx).add_path(("z",), 3)

        assert calls[0]["style"].indent == "    "

    def test_offers_a_copy_of_the_entries_already_there(self, store, spy) -> None:
        """Test that the store passes its reconstructor on, so whole entries are copied."""
        calls, _ = spy
        store.add_path(("z",), 3)

        assert calls[0]["style"].donor(1, "key_value") is not None

    def test_falls_back_to_the_inherited_style(self, ctx, spy) -> None:
        """Test the block created this session, which has no entry of its own to copy.

        Its contents would otherwise be written flush left, foreign to an indented file.
        """
        calls, _ = spy
        tree = ctx.lark.parse("blk<\n>\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)
        block = store.child(store.refs["blk"])
        block.fallback_style = EntryStyle(indent="    ")

        block.add_path(("z",), 3)

        assert calls[0]["style"].indent == "    "


class TestAddingAChain:
    """A key path written as one line, beside the lines writing the same block."""

    @staticmethod
    def store_of(ctx: ParseContext, text: str) -> ConfigStore:
        """Return a store over *text*."""
        tree = ctx.lark.parse(text, start="start")
        AddParent().visit(tree)
        return ConfigStore(tree, ctx)

    def test_goes_after_the_last_line_sharing_its_keys(self, chain_ctx) -> None:
        """Test that a component joins the others, spelling the type the way they do."""
        store = self.store_of(chain_ctx, "a%b = 1\na%c = 2\nx = 3\n")

        ref = store.add_path(("A", "d"), 4)

        assert store.render() == "a%b = 1\na%c = 2\na%d = 4\nx = 3"
        # The new line on its own; the store reads it together with the other two.
        assert len(ref.entry_nodes) == 1
        assert len(store.refs["A"].entry_nodes) == 3

    def test_follows_the_line_sharing_the_most_keys(self, chain_ctx) -> None:
        """Test that a line sharing two keys wins over a later one sharing only one."""
        store = self.store_of(chain_ctx, "a%b%c = 1\na%d = 2\n")

        store.add_path(("A", "B", "e"), 3)

        assert store.render() == "a%b%c = 1\na%b%e = 3\na%d = 2"

    def test_a_chain_sharing_no_key_goes_after_the_last_entry(self, chain_ctx) -> None:
        """Test a component of a type the file does not write yet."""
        store = self.store_of(chain_ctx, "a%b = 1\nx = 3\n")

        store.add_path(("n", "a"), 1)

        assert store.render() == "a%b = 1\nx = 3\nn%a = 1"


# A format whose blocks have nothing to close them, as a Rose section runs until the next
# header.
RUN_ON_GRAMMAR = """
    start: line* section*
    ?line: scalar | empty_line
    scalar: key "=" integer line_end -> key_value
    section: "[" key "]" line_end block -> key_block
    block: (scalar | empty_line)*
    empty_line: line_end
    line_end: ws* NEWLINE

    %import config.key
    %import config.integer
    %import config.ws
    %import config.NEWLINE
"""


class TestAddingAboveRunOnBlocks:
    """A new entry in a container whose blocks run on to what follows, kept in its order."""

    @staticmethod
    def store_of(text: str) -> ConfigStore:
        """Return a store over *text*, read with the grammar above and its two templates."""
        templates = {("start", "key_value"): "{key}={value}\n", ("start", "key_block"): "[{key}]\n"}
        ctx = ParseContext(compile_grammar(RUN_ON_GRAMMAR), templates)
        tree = ctx.lark.parse(text, start="start")
        AddParent().visit(tree)
        return ConfigStore(tree, ctx)

    def test_goes_above_the_first_block(self) -> None:
        """Test that the entry follows the last one above the blocks, not the last block.

        Written after the last block, it would be read as part of it.
        """
        store = self.store_of("a=1\n\n[s]\nx=2\n[t]\n")

        store.add_path(("b",), 3)

        assert store.render() == "a=1\nb=3\n\n[s]\nx=2\n[t]"

    def test_with_no_entry_above_the_blocks_goes_first(self) -> None:
        """Test a file starting with a block, which the entry goes above."""
        store = self.store_of("[s]\nx=2\n")

        store.add_path(("b",), 3)

        assert store.render() == "b=3\n[s]\nx=2"

    def test_a_block_still_goes_after_the_last_one(self) -> None:
        """Test that a new block is written where blocks go, after the others."""
        store = self.store_of("a=1\n[s]\nx=2\n")

        store.add_path(("t",), {})

        assert store.render() == "a=1\n[s]\nx=2\n[t]"

    def test_a_block_goes_below_the_lines_that_may_not_follow_one(self) -> None:
        """Test a first block, which goes below a blank line ending the container.

        After the last entry, the blank line would follow the block, which the rule of the
        container does not allow, so the container could not be written out.
        """
        store = self.store_of("a=1\n\n")

        store.add_path(("t",), {})

        assert store.render() == "a=1\n\n[t]"

    def test_an_entry_in_a_block_follows_its_last_entry(self) -> None:
        """Test that the rule is the container's: a block holds no block to go above."""
        store = self.store_of("[s]\nx=2\n[t]\n")
        block = store.child(store.refs["s"])

        block.add_path(("y",), 3)

        assert store.render() == "[s]\nx=2\ny=3\n[t]"

    def test_closed_blocks_leave_the_order_alone(self, ctx) -> None:
        """Test that where something closes a block, a new entry follows the last entry."""
        tree = ctx.lark.parse("a = 1\nblk<\n>\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)

        store.add_path(("z",), 3)

        assert store.render() == "a = 1\nblk<\n>\nz = 3"


def rec(a: int) -> dict:
    """Return the record ``"f", "a=<a>"``."""
    return {"value": "f", "a": a}


class TestResizingRecords:
    """A list of records, written one entry per record, growing and shrinking."""

    @staticmethod
    def store_of(ctx: ParseContext, text: str) -> ConfigStore:
        """Return a store over *text*."""
        tree = ctx.lark.parse(text, start="start")
        AddParent().visit(tree)
        return ConfigStore(tree, ctx)

    def test_a_new_record_goes_after_the_one_before_it_as_a_copy(self, ctx) -> None:
        """Test that the new line is spaced and punctuated like its neighbour."""
        store = self.store_of(ctx, 'r:  "f","a=1"\nr:  "f","a=2"\nx = 1\n')

        store.replace("r", [rec(1), rec(2), rec(3)], [0, 1, None])

        assert store.render() == 'r:  "f","a=1"\nr:  "f","a=2"\nr:  "f","a=3"\nx = 1'
        assert len(store.refs["r"].entry_nodes) == 3

    def test_a_new_first_record_goes_before_the_old_first(self, ctx) -> None:
        """Test a record put at the front of the list."""
        store = self.store_of(ctx, 'x = 1\nr: "f", "a=1"\n')

        store.replace("r", [rec(0), rec(1)], [None, 0])

        assert store.render() == 'x = 1\nr: "f", "a=0"\nr: "f", "a=1"'

    def test_the_records_that_go_are_removed_and_those_that_stay_written(self, ctx) -> None:
        """Test a list shrinking to one record, which also changes."""
        store = self.store_of(ctx, 'r: "f", "a=1"\nr: "f", "a=2"\nx = 1\n')

        store.replace("r", [rec(5)], [1])

        assert store.render() == 'r: "f", "a=5"\nx = 1'

    @pytest.mark.parametrize(
        ("values", "origins", "error"),
        [
            pytest.param([], [], ValueError, id="none-left"),
            pytest.param([rec(1), 3], [0, None], TypeError, id="not-a-record"),
        ],
    )
    def test_refuses_a_list_it_cannot_write_and_changes_nothing(self, ctx, values, origins, error) -> None:
        """Test the checks made before anything is written."""
        store = self.store_of(ctx, 'r: "f", "a=1"\n')

        with pytest.raises(error):
            store.replace("r", values, origins)

        assert store.render() == 'r: "f", "a=1"'

    def test_refuses_a_new_record_where_there_is_no_body(self, ctx) -> None:
        """Test a block merged from several, which a record could only be written beside."""
        store = self.store_of(ctx, 'r: "f", "a=1"\n')
        store.addable = False

        with pytest.raises(UnsupportedEntryError, match="no body"):
            store.replace("r", [rec(1), rec(2)], [0, None])

    def test_takes_back_the_records_it_wrote_when_one_cannot_be(self, ctx) -> None:
        """Test that a list the file cannot take leaves it as it was."""
        store = self.store_of(ctx, 'r: "f", "a=1"\nx = 1\n')
        real = ConfigStore._insert_record
        calls: list[int] = []

        def second_fails(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise UnsupportedEntryError("refused")
            return real(self, *args, **kwargs)

        with patch.object(ConfigStore, "_insert_record", second_fails), pytest.raises(UnsupportedEntryError):
            store.replace("r", [rec(1), rec(2), rec(3)], [0, None, None])

        assert store.render() == 'r: "f", "a=1"\nx = 1'


class TestUnaddableBlocks:
    """A container with no body in the file for a new entry to go into."""

    def test_refuses_an_addition(self, ctx) -> None:
        """Test that such a store says so rather than splicing where nothing is written."""
        tree = ctx.lark.parse("a = 1\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx, addable=False)

        with pytest.raises(UnsupportedEntryError, match="no body in the file"):
            store.add_path(("z",), 1)

    def test_a_child_inherits_the_flag_from_its_reference(self, ctx) -> None:
        """Test that ``child`` passes on what the reader decided about the block."""
        tree = ctx.lark.parse("blk<\n>\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)
        ref = store.refs["blk"]

        assert store.child(ref).addable
        assert not store.child(replace(ref, addable=False)).addable


class TestCreatedBlockStyle:
    """The style handed down to a block this session created."""

    def test_taken_from_a_sibling_block(self, ctx) -> None:
        """Test that a new block is laid out like the block next to it."""
        tree = ctx.lark.parse("old<\n  p = 1\n>\n", start="start")
        AddParent().visit(tree)

        assert ConfigStore(tree, ctx).created_block_style().indent == "  "

    def test_carries_a_copy_of_the_sibling_entries(self, ctx) -> None:
        """Test that the first entry of a new block is written like those of the last."""
        tree = ctx.lark.parse("old<\n  p = 1\n>\n", start="start")
        AddParent().visit(tree)

        assert ConfigStore(tree, ctx).created_block_style().donor(1, "key_value") is not None

    def test_taken_from_the_block_above_the_one_created(self, ctx) -> None:
        """Test that a block written among others copies the one above it, not the last."""
        tree = ctx.lark.parse("old<\n    p = 1\n>\nnew<\n>\nlast<\n  q = 1\n>\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)

        assert store.created_block_style(store.refs["new"].entry_nodes[0]).indent == "    "

    def test_falls_back_to_this_container_own(self, ctx) -> None:
        """Test that a block nested in a new block inherits rather than going canonical."""
        tree = ctx.lark.parse("blk<\n>\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)
        store.fallback_style = EntryStyle(indent="\t")

        assert store.created_block_style().indent == "\t"


class TestRemove:
    """Taking an entry out of the tree, and out of the references."""

    def test_unlinks_the_entry_and_forgets_it(self, store) -> None:
        """Test both halves, since a reference left behind would be edited into nothing."""
        store.remove("a")

        assert list(store.refs) == ["b"]
        assert store.render() == "b = 2"

    def test_unlinks_every_entry_that_wrote_the_key(self, ctx) -> None:
        """Test the file that assigns a key twice, where only the last is in the dict.

        Removing just that one would leave the earlier line, and the key would come back.
        """
        tree = ctx.lark.parse("a = 1\na = 2\nb = 3\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)
        assert len(store.refs["a"].entry_nodes) == 2

        store.remove("a")

        assert store.render() == "b = 3"

    def test_delegates_to_the_tree_edit(self, store) -> None:
        """Test that removal goes through the repair path, not a bare list removal.

        Entries and text may have to alternate, so what is left may need rejoining.
        """
        seen: list[Tree] = []
        entries = list(store.refs["a"].entry_nodes)

        with patch.object(config_store, "remove_entry_node", lambda node, info, reconstructor: seen.append(node)):
            store.remove("a")

        assert seen == entries


class TestReread:
    """Reading the container again, after the tree changed below it."""

    def test_reports_and_keeps_the_fresh_references(self, store) -> None:
        """Test that an entry gone from the tree is gone from the references."""
        container = store.tree
        container.children.remove(store.refs["a"].entry_nodes[0])

        refs = store.reread()

        assert list(refs) == ["b"]
        assert store.refs is refs

    def test_follows_the_block_a_reference_names(self, ctx) -> None:
        """Test that a nested store is pointed at the block just read for it."""
        tree = ctx.lark.parse("blk<\n  x = 1\n>\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)
        child = store.child(store.refs["blk"])
        merged = replace(store.refs["blk"], block_nodes=(Tree("block", []),), addable=False)

        child.reread(merged)

        assert child.tree is merged.block_node
        assert child.addable is False


class TestRender:
    """Writing the tree back out."""

    def test_reproduces_the_file_less_the_newline_parse_added(self, store) -> None:
        """Test the round trip, which is the property the whole package exists for."""
        assert store.render() == "a = 1\nb = 2"

    def test_works_on_a_copy(self, store) -> None:
        """Test that rendering twice gives the same text.

        The reconstructor mutates the tree it is given, so the store hands it a deep copy.
        """
        assert store.render() == store.render()

    def test_a_container_with_entries_left_reports_a_failure(self, ctx) -> None:
        """Test that a tree that cannot be written out raises, not comes back empty.

        Returning nothing would lose a file's contents; '' is only for no entries at all.
        """
        tree = ctx.lark.parse("a = 1\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)

        with patch.object(store.ctx.reconstructor, "reconstruct", _refuse), pytest.raises(UnexpectedInput):
            store.render()

    def test_an_emptied_container_still_writes_its_comments(self, ctx) -> None:
        """Test that what was never an entry survives every entry being deleted.

        Blank lines and comments are part of the file, so it is not an empty file.
        """
        tree = ctx.lark.parse("a = 1\n\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)

        store.remove("a")

        assert store.render() == ""
        assert store.refs == {}

    def test_an_emptied_container_a_grammar_cannot_derive_writes_nothing(self, ctx) -> None:
        """Test the fallback for a format whose start rule requires at least one entry.

        There is no text left to write for it, so the empty string is the honest answer.
        """
        tree = ctx.lark.parse("a = 1\n", start="start")
        AddParent().visit(tree)
        store = ConfigStore(tree, ctx)
        store.remove("a")

        with patch.object(store.ctx.reconstructor, "reconstruct", _refuse):
            assert store.render() == ""


def _refuse(tree: Tree) -> str:
    """Stand in for a reconstructor that cannot derive the tree it was given."""
    raise UnexpectedInput()


def test_render_strips_only_one_trailing_newline(ctx) -> None:
    """Test that a file ending in a blank line keeps it.

    ``parse`` appends one newline and one comes off; a second would eat a real blank line.
    """
    tree = ctx.lark.parse("a = 1\n\n", start="start")
    AddParent().visit(tree)

    assert ConfigStore(tree, ctx).render() == "a = 1\n"


def parsed(ctx: ParseContext, text: str) -> ConfigStore:
    """Return a store over *text*, parsed as the grammar's start rule."""
    tree = ctx.lark.parse(text, start="start")
    AddParent().visit(tree)
    return ConfigStore(tree, ctx)


class TestMergedChild:
    """The blocks of several keys, read as one."""

    def test_the_blocks_are_read_in_the_order_of_the_file(self, ctx) -> None:
        """Test that a key in several blocks reads as it is written last.

        ``c`` is written twice, and merged by the reader, so the order of the keys alone
        would read its ``x`` after the one of ``d`` written between its two blocks.
        """
        store = parsed(ctx, "c<\nx = 1\ny = 1\n>\nd<\nx = 2\n>\nc<\nz = 3\n>\n")

        merged = store.merged_child(["d", "c"])

        assert {key: entry_value(ref) for key, ref in merged.refs.items()} == {"x": 2, "y": 1, "z": 3}
        assert merged.file_order() == [("y", None), ("x", None), ("z", None)]

    def test_nothing_can_be_added(self, ctx) -> None:
        """Test that the store says its node is not one a new entry could go into."""
        store = parsed(ctx, "c<\nx = 1\n>\nd<\nx = 2\n>\n")

        assert not store.merged_child(["c", "d"]).addable

    @pytest.mark.parametrize(
        ("text", "entry_key", "key"),
        [
            ("c<\nx = 1\ny = 1\n>\nd<\nx = 2\n>\nc<\nz = 3\n>\n", "x", "d"),
            ("c<\nx = 1\ny = 1\n>\nd<\nx = 2\n>\nc<\nz = 3\n>\n", "y", "c"),
            ("c<\nx = 1\n>\nd<\nx = 2\n>\nc<\nx = 3\n>\n", "x", "c"),
        ],
        ids=["between", "only-in-one", "again-later"],
    )
    def test_the_block_writing_an_entry_last(self, ctx, text, entry_key, key) -> None:
        """Test that the key named is the one whose blocks hold the entry merged last."""
        store = parsed(ctx, text)

        assert store.block_writing_last(["c", "d"], entry_key) == key


class TestFillingAValuelessEntry:
    """Handing a scalar for an entry with no value to the rewrite, with a style to copy."""

    def test_delegates_with_the_style_of_the_entries_above(self, store) -> None:
        """Test that the entry becomes the one the rewrite reports, styled as ``a`` is."""
        valueless = replace(store.refs["b"], category="key_null", value_nodes=())
        store.refs["b"] = valueless
        filled = store.refs["a"]

        with patch.object(config_store, "fill_entry", return_value=filled) as fill:
            store.replace("b", 5)

        ref, ctx, key, value, style = fill.call_args.args
        assert (ref, ctx, key, value) == (valueless, store.ctx, "b", 5)
        assert style.donor(1, "key_value") is not None
        assert store.refs["b"] is filled

    def test_the_first_entry_has_no_style_to_copy(self, store) -> None:
        """Test that an entry below is not read: the format's template is the fallback."""
        store.refs["a"] = replace(store.refs["a"], category="key_null", value_nodes=())

        with patch.object(config_store, "fill_entry", return_value=store.refs["b"]) as fill:
            store.replace("a", 5)

        assert fill.call_args.args[4] == EntryStyle()

    def test_a_list_is_still_another_kind_of_entry(self, store) -> None:
        store.refs["a"] = replace(store.refs["a"], category="key_null", value_nodes=())

        with pytest.raises(TypeError, match="change the type"):
            store.replace("a", [1, 2])


class TestRename:
    """Writing another key over an entry's, which is otherwise left as it is."""

    def test_the_key_changes_and_nothing_else(self, ctx) -> None:
        store = parsed(ctx, "a  =  1\nb = 2\n")
        held = store.refs["a"]

        store.rename("a", "c")

        assert store.render() == "c  =  1\nb = 2"
        assert list(store.refs) == ["c", "b"]
        assert store.refs["c"] is held

    def test_a_block_keeps_its_contents(self, ctx) -> None:
        store = parsed(ctx, "blk<\n  x = 1\n>\n")
        body = store.refs["blk"].block_node

        store.rename("blk", "other")

        assert store.render() == "other<\n  x = 1\n>"
        assert store.refs["other"].block_node is body

    def test_a_key_assigned_more_than_once_is_renamed_in_each_place(self, ctx) -> None:
        store = parsed(ctx, "a = 1\nb = 2\na = 3\n")

        store.rename("a", "c")

        assert store.render() == "c = 1\nb = 2\nc = 3"

    def test_each_line_has_to_read_as_it_did_not_as_the_key_does(self, ctx) -> None:
        """Test a key whose lines are of two categories, a scalar and the list it reads as.

        A namelist's ``x = 1`` then ``x =`` reads as the 1, while its second line alone is
        valueless.
        """
        store = parsed(ctx, "a = 1\na = 2, 3\n")

        store.rename("a", "c")

        assert store.render() == "c = 1\nc = 2, 3"

    def test_the_new_key_is_normalised_for_the_references_only(self, chain_ctx) -> None:
        """Test that the file takes the key as spelled, and the references its dict form."""
        store = parsed(chain_ctx, "a = 1\n")

        store.rename("A", "New")

        assert store.render() == "New = 1"
        assert list(store.refs) == ["NEW"]

    @pytest.mark.parametrize("name", ["not valid", "", "b = 2\nc"], ids=["blank", "empty", "another-entry"])
    def test_a_name_the_grammar_does_not_read_as_a_key_there(self, ctx, name) -> None:
        store = parsed(ctx, "a = 1\n")

        with pytest.raises(ValueError, match="Not a valid configuration key here"):
            store.rename("a", name)
        assert store.render() == "a = 1"

    def test_a_block_written_one_component_per_line(self, chain_ctx) -> None:
        """Test that neither a chain nor a component of one has a key of its own."""
        store = parsed(chain_ctx, "t%x = 1\n")

        with pytest.raises(ValueError, match="not written under a key of its own"):
            store.rename("T", "u")
        with pytest.raises(ValueError, match="not written under a key of its own"):
            store.child(store.refs["T"]).rename("X", "y")
        assert store.render() == "t%x = 1"

    def test_a_list_of_records(self, ctx) -> None:
        store = parsed(ctx, 'r: "x", "a=1"\n')

        with pytest.raises(ValueError, match="not written under a key of its own"):
            store.rename("r", "s")

    def test_an_array_gathered_from_indexed_entries(self, store) -> None:
        store.refs["a"] = replace(store.refs["a"], values=(1,))

        with pytest.raises(ValueError, match="not written under a key of its own"):
            store.rename("a", "c")


TEMPLATES = {("start", "key_value"): "{key} = {value}\n", ("start", "key_list"): "{key} = {value}, {value}\n"}


def taking(type_changes: str, text: str) -> ConfigStore:
    """Return a store over *text*, under a parser taking the *type_changes* it is told."""
    return parsed(ParseContext(compile_grammar(GRAMMAR), TEMPLATES, type_changes=type_changes), text)


class TestTypeChanges:
    """A value of another type, taken or refused as the parser was made to."""

    TEXT = "b = 3,4\na = 1\n"

    @pytest.mark.parametrize(
        ("key", "value", "line", "shape"),
        [
            pytest.param("a", [1, 2], "a = 1,2", True, id="scalar-to-list"),
            pytest.param("b", 5, "b = 5", True, id="list-to-scalar"),
            pytest.param("a", "x", 'a = "x"', False, id="scalar-of-another-type"),
            pytest.param("a", ["x", "y"], 'a = "x","y"', False, id="scalar-to-list-of-another-type"),
            pytest.param("b", ["x", "y"], 'b = "x", "y"', False, id="list-of-another-type"),
        ],
    )
    @pytest.mark.parametrize("type_changes", ["refuse", "shape", "any"])
    def test_each_policy(self, type_changes: str, key: str, value: object, line: str, shape: bool) -> None:
        """Test what each policy takes, written as the entries above write theirs.

        ``"shape"`` takes a list for a scalar and the reverse, where the type stays.
        """
        store = taking(type_changes, self.TEXT)
        taken = type_changes == "any" or (type_changes == "shape" and shape)

        if not taken:
            with pytest.raises(TypeError, match="change"):
                store.replace(key, value)
            assert store.render() == self.TEXT.rstrip("\n")
            return
        store.replace(key, value)

        assert line in store.render().splitlines()
        assert store.refs[key].category == ("key_list" if isinstance(value, list) else "key_value")
        assert entry_value(store.refs[key]) == value

    def test_a_block_a_valueless_key_and_records_are_never_retyped(self) -> None:
        """Test the entries holding no scalar or list of them, whatever the policy."""
        store = taking("any", 'c<\nx = 1\n>\nr: "x", "a=1"\na = 1\n')
        store.refs["a"] = replace(store.refs["a"], category="key_null")

        with patch.object(config_store, "retype_entry") as retype:
            for key, value in [("c", 5), ("r", [1, 2]), ("a", [1, 2])]:
                with pytest.raises(TypeError):
                    store.replace(key, value)
        retype.assert_not_called()

    @pytest.mark.parametrize("type_changes", ["shape", "any"])
    def test_a_skipped_position_is_refused_alike_under_both(self, type_changes: str) -> None:
        """Test that a position the file skips, having no type, does not decide the policy.

        Both policies then refuse the change for the same reason, the positions left unset.
        """
        store = taking(type_changes, "b = 3,4\n")
        store.refs["b"] = replace(store.refs["b"], value_nodes=(store.refs["b"].value_nodes[0], None))

        with pytest.raises(ValueError, match="leaves positions unset"):
            store.replace("b", 5)

    @pytest.mark.parametrize("type_changes", ["shape", "any"])
    def test_a_list_of_mixed_types_changes_shape_only_under_any(self, type_changes: str) -> None:
        """Test that ``"shape"`` takes no list whose values are not all of one type."""
        store = taking(type_changes, "m = 'x', 2\n")

        if type_changes == "shape":
            with pytest.raises(TypeError, match="change value type"):
                store.replace("m", [2, "y"])
            return
        store.replace("m", [2, "y"])

        assert store.render() == "m = 2, 'y'"

    def test_a_value_the_format_cannot_write_is_not_a_change_of_type(self) -> None:
        """Test that ``UnsupportedEntryError``, a ``TypeError``, is raised as it is."""
        store = taking("any", "m = 'x', 2\n")

        with (
            patch.object(config_store, "retype_entry") as retype,
            pytest.raises(UnsupportedEntryError, match="in the list"),
        ):
            store.replace("m", ["x", 2, object()])
        retype.assert_not_called()


class TestFileOrder:
    def test_a_key_assigned_again_is_where_it_is_last_written(self, ctx) -> None:
        """Test that a key assigned again moves behind the keys written in between."""
        store = parsed(ctx, "a = 1\nb = 2\na = 3\nc = 4\n")

        assert list(store.refs) == ["a", "b", "c"]
        assert store.file_order() == [("b", None), ("a", None), ("c", None)]

    @pytest.mark.parametrize(
        ("repeated_blocks", "order"),
        [("separate", [("c", 0), ("b", None), ("c", 1)]), ("merge", [("b", None), ("c", None)])],
    )
    def test_a_block_written_twice(self, repeated_blocks: str, order: list) -> None:
        """Test each occurrence a format keeps apart in its place, a merge at the last."""
        ctx = ParseContext(compile_grammar(GRAMMAR), {}, repeated_blocks=repeated_blocks)
        store = parsed(ctx, "c<\nx = 1\n>\nb = 2\nc<\nx = 3\n>\n")

        assert store.file_order() == order

    def test_a_key_read_from_its_first_entry_is_where_it_is_first_written(self) -> None:
        """Test that a format reading the first entry of a key places the key there."""
        ctx = ParseContext(compile_grammar(GRAMMAR), {}, repeated_keys="first")
        store = parsed(ctx, "a = 1\nb = 2\na = 3\nc = 4\n")

        assert store.file_order() == [("a", None), ("b", None), ("c", None)]

    def test_each_record_is_where_the_file_writes_it(self, ctx) -> None:
        """Test records of one key with another key between them, as a field table has."""
        store = parsed(ctx, 'r: "x", "a=1"\nb = 2\nr: "y", "a=2"\n')

        assert list(store.refs) == ["r", "b"]
        assert store.file_order() == [("r", 0), ("b", None), ("r", 1)]
