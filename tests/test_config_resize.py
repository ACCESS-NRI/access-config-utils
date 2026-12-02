# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for rewriting an entry where it stands: a list resized, a null key filled.

The grammar below is small but real, because what is under test is the round trip through
Lark: the text written out with markers, the candidates parsed back, and the check that a
candidate changes nothing outside the entry. Its lines wrap their entry, so that the line
ending sits outside the entry and the way down from the line to the entry is not empty, and
a list may continue onto the next line after a comma, so that both layouts are reachable.

The candidates are scripted by patching ``layout_candidates`` only where a rejection branch
needs a candidate no real layout produces.
"""

from dataclasses import replace
from unittest.mock import patch

import pytest
from lark import Tree

from access.config import config_resize
from access.config.config_resize import fill_entry, resize_entry, retype_entry
from access.config.config_store import ConfigStore
from access.config.entry_style import EntryStyle, probe_entry_style
from access.config.grammar_compiled import ParseContext, compile_grammar
from access.config.grammar_values import UnsupportedEntryError
from access.config.list_layout import align_values
from access.config.tree_navigation import AddParent
from access.config.tree_reader import EntryRef, entry_value

GRAMMAR = """
    start: (line | empty_line)*
    line: listed line_end
    listed: ws* key eq ws* value (comma ws* value | comma line_end ws* value)+ -> key_list
    eq: ws* "="
    comma: ws* ","
    ?value: integer | string
    empty_line: line_end
    line_end: (comment | ws*) NEWLINE

    %import config.key
    %import config.integer
    %import config.string
    %import config.comment
    %import config.ws
    %import config.NEWLINE
"""


@pytest.fixture(scope="module")
def ctx() -> ParseContext:
    """Return a context over the grammar above, with a real reconstructor."""
    return ParseContext(compile_grammar(GRAMMAR), {})


def store_of(ctx: ParseContext, text: str) -> ConfigStore:
    """Return a store over *text*, parsed as the grammar's start rule."""
    tree = ctx.lark.parse(text, start="start")
    AddParent().visit(tree)
    return ConfigStore(tree, ctx)


def resize(store: ConfigStore, values: list, origins: list | None = None) -> EntryRef:
    """Resize the list under ``a``, matching old and new values unless told how."""
    ref = store.refs["a"]
    if origins is None:
        origins = align_values(entry_value(ref), values)
    store.refs["a"] = resize_entry(ref, store.ctx, "a", values, origins)
    return store.refs["a"]


class TestResizing:
    """Lists that grow and shrink, laid out around the elements that stay."""

    @pytest.mark.parametrize(
        ("values", "written"),
        [
            pytest.param([1, 2, 3], "a = 1, 2, 3", id="append"),
            pytest.param([0, 1, 2], "a = 0, 1, 2", id="prepend"),
            pytest.param([1, 9, 2], "a = 1, 9, 2", id="insert"),
        ],
    )
    def test_an_inline_list(self, ctx, values, written) -> None:
        """Test a list on one line, where a new element copies the inline separator."""
        store = store_of(ctx, "a = 1, 2\n")

        resize(store, values)

        assert store.render() == written

    def test_a_list_a_line_per_element(self, ctx) -> None:
        """Test that the comment closing the list stays on its last line.

        The comment is in the line ending, outside the entry; the last element must keep it.
        """
        store = store_of(ctx, "a = 1,\n    2  # two\n")

        resize(store, [1, 2, 3])

        assert store.render() == "a = 1,\n    2,\n    3  # two"

    def test_a_comment_between_elements_is_not_copied(self, ctx) -> None:
        """Test that a new element ends its line like the others, without their comment."""
        store = store_of(ctx, "a = 1,  # one\n    2,\n    3\n")

        resize(store, [1, 2, 3, 4], [0, 1, 2, None])

        assert store.render() == "a = 1,  # one\n    2,\n    3,\n    4"

    def test_a_windows_line_end_survives_a_comment_before_it(self, ctx) -> None:
        """Test that a new element ends its line as the others do, carriage return and all.

        The comment rule holds the carriage return: blanking the comment must keep it.
        """
        store = store_of(ctx, "a = 1,  # one\r\n    2\r\n")

        resize(store, [1, 2, 3])

        assert store.render() == "a = 1,  # one\r\n    2,\r\n    3\r"

    def test_keeps_the_entry_node(self, ctx) -> None:
        """Test that the references to the entry, and so the dict's, stay good."""
        store = store_of(ctx, "a = 1, 2\n")
        entry = store.refs["a"].entry_nodes[0]

        ref = resize(store, [1, 2, 3])

        assert ref.entry_nodes == (entry,)
        assert [node.parent for node in ref.value_nodes] == [entry] * 3

    def test_a_new_value_of_another_type_in_a_list_of_mixed_types(self, ctx) -> None:
        """Test that a value its neighbours cannot hold takes the format's preference.

        Only a list of mixed types takes one, such as a Fortran derived type's components.
        """
        store = store_of(ctx, "a = 'x', 2\n")

        resize(store, ["x", 2, "y"], [0, 1, None])

        assert store.render() == "a = 'x', 2, \"y\""

    def test_a_changed_value_keeps_its_place(self, ctx) -> None:
        """Test that a value taking an old element's place is written in its notation."""
        store = store_of(ctx, "a = 1, 2\n")

        resize(store, [1, 7, 3], [0, 1, None])

        assert store.render() == "a = 1, 7, 3"

    def test_unchanged_values_keep_their_text(self, ctx) -> None:
        """Test that a value standing in for an equal old one is written as it was."""
        store = store_of(ctx, "a = 'x', 2\n")

        resize(store, ["x", 2, 3], [0, 1, None])

        assert store.render() == "a = 'x', 2, 3"


class TestRefused:
    """What cannot be resized, and why."""

    def test_fewer_than_two_elements(self, ctx) -> None:
        """Test that a list keeps at least two elements, since one is a scalar."""
        store = store_of(ctx, "a = 1, 2\n")

        with pytest.raises(ValueError, match="at least two elements"):
            resize(store, [1], [0])

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            pytest.param(lambda ref: replace(ref, entry_nodes=ref.entry_nodes * 2), "more than once", id="twice"),
            pytest.param(lambda ref: replace(ref, values=(1, 2)), "array qualifiers", id="qualified"),
            pytest.param(lambda ref: replace(ref, value_nodes=(None, ref.value_nodes[1])), "unset", id="skipped"),
            pytest.param(
                lambda ref: replace(ref, value_nodes=(Tree("repeat", []), ref.value_nodes[1])),
                "repeat count",
                id="repeat",
            ),
        ],
    )
    def test_values_not_written_one_per_node(self, ctx, change, reason) -> None:
        """Test each shape whose values are not one token apiece in a single entry."""
        store = store_of(ctx, "a = 1, 2\n")
        store.refs["a"] = change(store.refs["a"])

        with pytest.raises(ValueError, match=reason):
            resize(store, [1, 2, 3], [0, 1, None])
        assert store.render() == "a = 1, 2"

    def test_an_element_standing_in_for_one_of_another_type(self, ctx) -> None:
        """Test that a value keeps the type of the element whose place it takes."""
        store = store_of(ctx, "a = 1, 2\n")

        with pytest.raises(TypeError, match="change value type"):
            resize(store, ["x", 2, 3], [0, 1, None])

    def test_a_new_value_of_another_type_than_the_list(self, ctx) -> None:
        """Test that a list whose elements are all of one type gains only that type.

        A model reading the list into an array of that type would misread it, or refuse it.
        """
        store = store_of(ctx, "a = 1, 2\n")

        with pytest.raises(TypeError, match="whose elements are all of type int"):
            resize(store, [1, 2, "x"], [0, 1, None])

        assert store.render() == "a = 1, 2"

    def test_a_new_value_no_type_can_hold(self, ctx) -> None:
        """Test that a value the format has no notation for is refused.

        A list of one type takes only that type, which it has a notation for, so the list is
        a mixed one.
        """
        store = store_of(ctx, "a = 'x', 2\n")

        with pytest.raises(UnsupportedEntryError, match="cannot store"):
            resize(store, ["x", 2, object()], [0, 1, None])


class TestCandidates:
    """The checks a candidate text has to pass before it is used."""

    def test_the_first_candidate_that_passes_every_check_is_used(self, ctx) -> None:
        """Test each reason a candidate is passed over, then one that is used.

        Passed over: two nodes; no list; or a changed line, as when a comment is added to
        the line ending, which is outside the entry.
        """
        store = store_of(ctx, "a = 1, 2\n")
        candidates = ["a = 1, 2, 3\nb = 4, 5\n", "\n", "a = 1, 2, 3  # new\n", "a = 1, 2, 3\n"]

        with patch.object(config_resize, "layout_candidates", lambda *args: candidates):
            resize(store, [1, 2, 3], [0, 1, None])

        assert store.render() == "a = 1, 2, 3"

    @pytest.mark.parametrize(
        "candidate",
        [
            pytest.param("a = = 1\n", id="does-not-parse"),
            pytest.param("a = 1, 2, 4\n", id="other-values"),
            pytest.param("a = 1, 2, 3  # new\n", id="changes-the-line-outside-the-entry"),
        ],
    )
    def test_no_candidate_reads_back(self, ctx, candidate) -> None:
        """Test that a list no layout can write is refused, leaving the file alone.

        The last candidate reads back as the list, but its comment is in the line ending,
        outside the entry, so the old line would drop it: refused, not written differently.
        """
        store = store_of(ctx, "a = 1, 2\n")

        with (
            patch.object(config_resize, "layout_candidates", lambda *args: [candidate]),
            pytest.raises(UnsupportedEntryError, match="No layout"),
        ):
            resize(store, [1, 2, 3], [0, 1, None])
        assert store.render() == "a = 1, 2"

    def test_a_candidate_the_reader_rejects(self, ctx) -> None:
        """Test that a candidate whose entry cannot be read is passed over."""
        store = store_of(ctx, "a = 1, 2\n")

        def refuse(tree, context):
            raise ValueError("unreadable")

        with (
            patch.object(config_resize, "read_entries", refuse),
            pytest.raises(UnsupportedEntryError),
        ):
            resize(store, [1, 2, 3], [0, 1, None])


FILL_GRAMMAR = """
    start: (line | empty_line)*
    line: (scalar | null) line_end
    scalar: ws* key eq ws* value -> key_value
    null: ws* key eq -> key_null
    eq: ws* EQ
    EQ: "=" | ":"
    ?value: integer | string
    empty_line: line_end
    line_end: (comment | ws*) NEWLINE

    %import config.key
    %import config.integer
    %import config.string
    %import config.comment
    %import config.ws
    %import config.NEWLINE
"""


@pytest.fixture(scope="module")
def fill_ctx() -> ParseContext:
    """Return a context over a grammar with valueless entries, which declares a new one."""
    return ParseContext(compile_grammar(FILL_GRAMMAR), {("start", "key_value"): "{key} = {value}\n"})


def filled(ctx: ParseContext, text: str, value: object, style: EntryStyle | None = None) -> ConfigStore:
    """Return a store over *text* after ``a``, which has no value, is given *value*."""
    store = store_of(ctx, text)
    store.refs["a"] = fill_entry(store.refs["a"], ctx, "a", value, style or EntryStyle())
    return store


class TestFill:
    """A valueless entry given a value, on the line it has."""

    @pytest.mark.parametrize(
        ("text", "written"),
        [
            ("a =\nb = 1\n", "a = 5\nb = 1"),
            ("  a   =\n", "  a   = 5"),
            ("a =   \n", "a = 5   "),
            ("a =  # why\n", "a = 5  # why"),
            ("a =# why\n", "a = 5# why"),
            ("a =\r\nb = 1\r\n", "a = 5\r\nb = 1\r"),
        ],
        ids=["plain", "spaced", "trailing-blanks", "comment", "tight-comment", "crlf"],
    )
    def test_the_value_goes_after_the_punctuation_and_the_line_stays(self, fill_ctx, text, written) -> None:
        """Test that only the value is new: the indent, comment and line end stay."""
        assert filled(fill_ctx, text, 5).render() == written

    def test_the_entry_becomes_one_with_a_value_and_keeps_its_node(self, fill_ctx) -> None:
        """Test that the reference is to the same node, now a ``key_value`` with a value."""
        store = store_of(fill_ctx, "a =\n")
        entry = store.refs["a"].entry_nodes[0]

        ref = fill_entry(store.refs["a"], fill_ctx, "a", 5, EntryStyle())

        assert ref.category == "key_value"
        assert ref.entry_nodes == (entry,)
        assert entry_value(ref) == 5
        assert ref.value_nodes[0].parent is entry

    def test_the_value_is_written_as_a_neighbour_writes_one(self, fill_ctx) -> None:
        """Test that the spacing before the value is the one a new entry would have.

        The style of the entries around it is what a new entry copies, so it is asked for.
        """
        store = store_of(fill_ctx, "b =1\na =\n")
        style = probe_entry_style(store.tree, fill_ctx.reconstructor)

        store.refs["a"] = fill_entry(store.refs["a"], fill_ctx, "a", 5, style)

        assert store.render() == "b =1\na =5"

    def test_a_key_the_file_assigns_more_than_once(self, fill_ctx) -> None:
        store = store_of(fill_ctx, "a =\na =\n")

        with pytest.raises(ValueError, match="assigns it more than once"):
            fill_entry(store.refs["a"], fill_ctx, "a", 5, EntryStyle())

    def test_a_value_the_format_cannot_write(self, fill_ctx) -> None:
        store = store_of(fill_ctx, "a =\n")

        with pytest.raises(UnsupportedEntryError, match="into the valueless 'a'"):
            fill_entry(store.refs["a"], fill_ctx, "a", 1.5, EntryStyle())
        assert store.render() == "a ="

    def test_punctuation_a_new_entry_does_not_write(self, fill_ctx) -> None:
        """Test that an entry written another way than a new one would be is refused.

        Where the value goes is read off a new entry, which here writes ``=``.
        """
        store = store_of(fill_ctx, "a :\n")

        with pytest.raises(UnsupportedEntryError, match="into the valueless 'a'"):
            fill_entry(store.refs["a"], fill_ctx, "a", 5, EntryStyle())
        assert store.render() == "a :"

    def test_a_candidate_that_does_not_read_back(self, fill_ctx) -> None:
        """Test that a line that would not read as the value asked for is not written."""
        store = store_of(fill_ctx, "a =\n")

        with (
            patch.object(config_resize, "_filled_texts", return_value=["a = 6\n"]),
            pytest.raises(UnsupportedEntryError, match="into the valueless 'a'"),
        ):
            fill_entry(store.refs["a"], fill_ctx, "a", 5, EntryStyle())
        assert store.render() == "a ="

    @pytest.mark.parametrize(
        ("rest", "texts"),
        [
            (" = \n", ["a = 5\n", "a = 5 \n"]),
            ("=\r\n", ["a= 5\r\n"]),
            (" =  # why\n", ["a = 5  # why\n"]),
            (" :\n", []),
            (" (1) =\n", []),
        ],
        ids=["blanks-dropped-first", "nothing-to-drop", "comment-kept", "other-punctuation", "not-at-the-start"],
    )
    def test_the_ways_to_write_the_value_into_the_line(self, rest, texts) -> None:
        """Test the candidates offered, and that the one dropping trailing blanks is first.

        Blanks left after a value are kept only where the grammar holds them outside the
        entry, which is found out by trying the text without them first.
        """
        assert config_resize._filled_texts("a", rest, " = ", "5") == texts


RETYPE_GRAMMAR = """
    start: (line | empty_line)*
    line: (scalar | listed) line_end
    scalar: ws* key eq ws* value -> key_value
    listed: ws* key eq ws* value (comma ws* value)+ -> key_list
    eq: ws* "="
    comma: ws* ","
    ?value: integer | string
    empty_line: line_end
    line_end: (comment | ws*) NEWLINE

    %import config.key
    %import config.integer
    %import config.string
    %import config.comment
    %import config.ws
    %import config.NEWLINE
"""


INFERRED_GRAMMAR = """
    start: (line | empty_line)*
    line: (bare | bare_list | pair | pair_list) line_end
    bare: ws* key eq ws* inferred_text -> key_value
    bare_list: ws* key eq ws* inferred_text (comma ws* inferred_text)+ -> key_list
    pair: ws* "\\"" key "\\"" comma ws* inferred_string -> key_value
    pair_list: ws* "\\"" key "\\"" comma ws* inferred_string (comma ws* inferred_string)+ -> key_list
    eq: ws* "="
    comma: ws* ","
    empty_line: line_end
    line_end: ws* NEWLINE

    %import config.key
    %import config.inferred_string
    %import config.inferred_text
    %import config.ws
    %import config.NEWLINE
"""


@pytest.fixture(scope="module")
def retype_ctx() -> ParseContext:
    """Return a context over a grammar of scalars and lists, declaring a new one of each."""
    templates = {("start", "key_value"): "{key} = {value}\n", ("start", "key_list"): "{key} = {value}, {value}\n"}
    return ParseContext(compile_grammar(RETYPE_GRAMMAR), templates)


def retyped(ctx: ParseContext, text: str, value: object) -> ConfigStore:
    """Return a store over *text* after ``a`` is given *value*, written as those above."""
    store = store_of(ctx, text)
    upto = store.refs["a"].entry_nodes[0]
    style = probe_entry_style(store.tree, ctx.reconstructor, upto=store.tree.children.index(upto.parent))
    store.refs["a"] = retype_entry(store.refs["a"], ctx, "a", value, style)
    return store


class TestRetype:
    """An entry given a value of another type, on the line it has."""

    @pytest.mark.parametrize(
        ("text", "value", "written"),
        [
            ("a = 'x'  # why\nb = 1\n", ["y", "z"], "a = 'y', 'z'  # why\nb = 1"),
            ("  a = 1, 2  # why\n", 3, "  a = 3  # why"),
            ("a = 1, 2\n", ["x", "y", "z"], 'a = "x", "y", "z"'),
            ("a = 1 # why\n", "x", 'a = "x" # why'),
        ],
        ids=["scalar-to-list", "list-to-scalar", "list-of-another-type", "scalar-of-another-type"],
    )
    def test_the_values_change_and_the_rest_of_the_line_stays(self, retype_ctx, text, value, written) -> None:
        """Test that only the values are new: the indent, the spacing and the comment stay.

        A value the old one's rule writes, as a string writes a string, keeps its quotes.
        """
        assert retyped(retype_ctx, text, value).render() == written

    def test_a_value_the_old_rule_cannot_write_is_written_as_a_neighbour_writes_one(self, retype_ctx) -> None:
        """Test that the quotes of a list above are copied, where an integer has none."""
        store = retyped(retype_ctx, "b = 'p', 'q'\na = 1\n", ["x", "y"])

        assert store.render() == "b = 'p', 'q'\na = 'x', 'y'"

    def test_a_value_the_old_rule_writes_is_written_by_it(self) -> None:
        """Test a bare value a new entry would quote, as a field table quotes one.

        The template's ``"a", "5"`` would put a quoted value on a line that takes none.
        """
        templates = {("start", "key_value"): '"{key}", {value}\n', ("start", "key_list"): '"{key}", {value}, {value}\n'}
        ctx = ParseContext(compile_grammar(INFERRED_GRAMMAR), templates)

        assert retyped(ctx, "a = old\n", 5).render() == "a = 5"
        assert retyped(ctx, "a = old\n", "new").render() == "a = new"
        assert retyped(ctx, "a = old\n", [5, 6]).render() == "a = 5, 6"

    def test_the_entry_becomes_one_of_the_new_kind_and_keeps_its_node(self, retype_ctx) -> None:
        """Test that the reference is to the same node, now a ``key_list``."""
        store = store_of(retype_ctx, "a = 1\n")
        entry = store.refs["a"].entry_nodes[0]

        ref = retype_entry(store.refs["a"], retype_ctx, "a", ["x", "y"], EntryStyle())

        assert ref.category == "key_list"
        assert ref.entry_nodes == (entry,)
        assert entry.data == "key_list"
        assert entry_value(ref) == ["x", "y"]
        assert all(node.parent is entry for node in ref.value_nodes)

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            pytest.param(lambda ref: replace(ref, entry_nodes=ref.entry_nodes * 2), "more than once", id="twice"),
            pytest.param(lambda ref: replace(ref, values=(1, 2)), "array qualifiers", id="qualified"),
            pytest.param(lambda ref: replace(ref, value_nodes=(None, ref.value_nodes[1])), "unset", id="skipped"),
            pytest.param(
                lambda ref: replace(ref, value_nodes=(Tree("repeat", []), ref.value_nodes[1])),
                "repeat count",
                id="repeat",
            ),
        ],
    )
    def test_values_not_written_one_per_node(self, retype_ctx, change, reason) -> None:
        """Test that what says more than the values, which new text drops, is refused."""
        store = store_of(retype_ctx, "a = 1, 2\n")
        store.refs["a"] = change(store.refs["a"])

        with pytest.raises(ValueError, match=f"Cannot change the type of 'a': .*{reason}"):
            retype_entry(store.refs["a"], retype_ctx, "a", "x", EntryStyle())
        assert store.render() == "a = 1, 2"

    def test_a_list_written_over_several_lines(self, ctx) -> None:
        """Test that the line breaks between the values, and comments, are not dropped."""
        text = "a = 1,  # one\n  2  # two\n"
        store = store_of(ctx, text)

        with pytest.raises(ValueError, match="Cannot change the type of 'a': .*several lines"):
            retype_entry(store.refs["a"], ctx, "a", ["x", "y"], EntryStyle())
        assert store.render() == text.rstrip("\n")

    @pytest.mark.parametrize("value", [[], ["x"]], ids=["empty", "one"])
    def test_a_list_of_fewer_than_two_values(self, retype_ctx, value) -> None:
        """Test that a single value is a scalar, as it is for a list that changes length."""
        store = store_of(retype_ctx, "a = 1\n")

        with pytest.raises(ValueError, match="at least two elements"):
            retype_entry(store.refs["a"], retype_ctx, "a", value, EntryStyle())
        assert store.render() == "a = 1"

    def test_a_value_the_format_cannot_write(self, retype_ctx) -> None:
        store = store_of(retype_ctx, "a = 1\n")

        with pytest.raises(UnsupportedEntryError, match="cannot write 1.5 into 'a' where it stands"):
            retype_entry(store.refs["a"], retype_ctx, "a", 1.5, EntryStyle())
        assert store.render() == "a = 1"

    def test_a_candidate_that_does_not_read_back(self, retype_ctx) -> None:
        """Test that a line that would not read as the value asked for is not written."""
        store = store_of(retype_ctx, "a = 1\n")

        with (
            patch.object(config_resize, "_values_text", return_value="6"),
            pytest.raises(UnsupportedEntryError, match="where it stands"),
        ):
            retype_entry(store.refs["a"], retype_ctx, "a", "x", EntryStyle())
        assert store.render() == "a = 1"
