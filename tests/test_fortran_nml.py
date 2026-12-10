# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Fortran namelist dialect.

Two halves. The first has a test per rule of the grammar, or per assumption its comments
state -- why a terminal carries a lookahead, why a rule is named not aliased, why one
whitespace run belongs to the ``eq`` rule. Grouping them by rule is what makes an untested
construct visible as an empty spot rather than an absence nobody notices.

The second half covers the round trip: reading a file, changing it, and writing it back with
that change and nothing else. Almost every test asserts byte-exact output as well
as the value read, because for this package the text is half the result.

One end-to-end test closes the file. The focused tests prove each rule; that one proves they
compose, over a file carrying comments, blank lines, free text and several groups at once.
"""

import logging
import re
from collections import Counter
from pathlib import Path

import pytest
from conftest import assert_canonical_entry, canonical_rows, chain_rows
from lark.exceptions import UnexpectedInput

from access.config.fortran_nml import FortranNMLParser
from access.config.grammar_compiled import compile_grammar
from access.config.grammar_values import UnsupportedEntryError


@pytest.fixture(scope="module")
def parser():
    """Fixture instantiating the parser."""
    return FortranNMLParser()


# A group every line of which a comma opens, the first included, as f90nml formats CICE's.
FIRST_COMMA_GROUP = "&setup_nml\n  , histfreq = 'd', 'm'\n  , hist_avg = .true.\n/\n"


# =============================================================================
# The grammar
# =============================================================================


class TestOneTokenOfLookahead:
    """The grammar as LALR reads it: what Lark builds, and what it settles on its own."""

    def test_the_grammar_is_compiled_for_lalr(self, parser) -> None:
        """Test that a namelist is read by LALR: Earley took 40 s over a UM file."""
        assert compile_grammar(parser.grammar, parser.algorithm).lark.options.parser == "lalr"

    def test_the_conflicts_lark_settles_are_the_known_ones(self, parser, caplog) -> None:
        """Test that Lark goes on reading, where it could close a rule, only where meant.

        It settles such a choice without a word, so a new one is a reading nobody chose.
        """
        with caplog.at_level(logging.DEBUG, logger="lark"):
            compile_grammar.__wrapped__(parser.grammar, parser.algorithm)
        log = "\n".join(caplog.messages)
        settled = Counter(
            re.findall(r"Shift/Reduce conflict for terminal (\w+): \(resolving as shift\)\n \* <(\w+) :", log)
        )
        ends_a_line = ("COMMENT", "NEWLINE", "WS")
        starts_a_key = ("WS_KEY", "NAME")
        # Each conflict, and the number of states of the parser it is in: one more state is
        # one more place where Lark chose.
        known = {
            # A line goes on to its separator and its line break: it does not stop short.
            **{(terminal, "nml_line"): 2 for terminal in ends_a_line},
            **{(terminal, "_line_tail"): 3 for terminal in ends_a_line},
            # The line break after the name of a group is the group's, not its body's.
            **{(terminal, "empty_line"): 1 for terminal in (*ends_a_line, *starts_a_key)},
            # A comma before an assignment joins it to the line: it does not end the line.
            **{(terminal, "separator"): 4 for terminal in starts_a_key},
        }

        assert sum(settled.values()) == log.count("Shift/Reduce")
        # A grammar is built twice, the first time to see which start rules it has.
        assert settled == {conflict: 2 * states for conflict, states in known.items()}

    @pytest.mark.parametrize(
        ("text", "terminal"),
        [
            (" ,\n 3", "NULL_ON"),
            (",\n , ,", "NULL_ON"),
            (" , ! one\n 'a'", "NULL_ON"),
            (" ,\r\n 3", "NULL_ON"),
            (" ,\n/", "LAST_COMMA"),
            (" , b = 2", "LAST_COMMA"),
            (" ,\n b = 2", "LAST_COMMA"),
            (" , ! one\n/", "LAST_COMMA"),
        ],
    )
    def test_a_comma_ending_a_null_is_either_the_last_or_one_going_on(self, parser, text, terminal) -> None:
        """Test that ``LAST_COMMA`` and ``NULL_ON`` never match the same comma.

        Both are offered in the same places at one priority, and Lark tries the longer
        pattern first, so a change to either would otherwise decide which is read.
        """
        lark = compile_grammar(parser.grammar, parser.algorithm).lark
        patterns = {t.name: t.pattern.to_regexp() for t in lark.terminals}

        assert [name for name in ("LAST_COMMA", "NULL_ON") if re.match(patterns[name], text)] == [terminal]


class TestGroupDelimiters:
    """``nml_start`` and ``nml_end``: how a namelist group opens and closes."""

    @pytest.mark.parametrize(
        "source",
        [
            "&LIST TEST='a'/",
            "&LIST\nTEST='a'/",
            "&LIST\nTEST='a'\n/",
            "&LIST\nTEST='a'\n&end",
            "&LIST\nTEST='a'\n&End",
            "&LIST\nTEST='a'\n&END",
        ],
    )
    def test_a_group_closes_with_a_slash_or_an_end_token(self, parser, source) -> None:
        """Test both terminators, in either case, with or without a line of their own.

        ``&end`` is the older spelling, matched case-insensitively (``/&end/i``).
        """
        assert dict(parser.parse(source)) == {"LIST": {"TEST": "a"}}

    @pytest.mark.parametrize(
        "source",
        [
            "$g\n x = 1\n$end\n",
            "$g\n x = 1\n/\n",
            "&g\n x = 1\n$end\n",
            "$g\n x = 1\n&end\n",
        ],
    )
    def test_a_group_may_open_with_a_dollar(self, parser, source) -> None:
        """Test the older ``$`` delimiter, and that the one written is the one written back.

        Each delimiter is its own rule; an anonymous literal would come back as ``&``.
        """
        config = parser.parse(source)

        assert dict(config["G"]) == {"X": 1}
        assert str(config) == source

    def test_a_bare_dollar_does_not_close_a_group(self, parser) -> None:
        """Test that ``$name … $`` is refused, as gfortran refuses it.

        Some readers take it (f90nml's ``dollar.nml``), but gfortran gives iostat 5010.
        """
        with pytest.raises(UnexpectedInput):
            parser.parse("$g\n x = 1\n$\n")

    def test_the_group_name_may_be_followed_by_the_body_on_one_line(self, parser) -> None:
        """Test the optional ``line_end`` between the group name and its block."""
        source = "&LIST TEST='a' Z=1/"
        config = parser.parse(source)

        assert dict(config["LIST"]) == {"TEST": "a", "Z": 1}
        assert str(config) == source

    def test_the_ampersand_may_be_indented(self, parser) -> None:
        """Test the ``ws*`` of ``nml_start``: a group need not begin in the first column."""
        source = "  &LIST\nTEST='a'\n  /\n"
        config = parser.parse(source)

        assert dict(config) == {"LIST": {"TEST": "a"}}
        assert str(config) == source

    def test_several_groups_in_one_file(self, parser) -> None:
        """Test the repetition in ``start``, and that the groups keep the order written."""
        source = "&A\nX = 1\n/\n&B\nY = 2\n/\n"
        config = parser.parse(source)

        assert list(config) == ["A", "B"]
        assert str(config) == source

    @pytest.mark.parametrize("source", ["&g x = 1 /", "&g x = 1 &end", "&g x = 1\t$END", "&g\n x = 1 &End\n"])
    def test_a_blank_may_come_before_the_terminator(self, parser, source) -> None:
        """Test ``WS_END``: the blank after the last value goes with any terminator."""
        config = parser.parse(source)

        assert dict(config["G"]) == {"X": 1}
        assert str(config) == source

    @pytest.mark.parametrize(
        "source",
        ["&g\n x = 1\n/  \n", "&g\n x = 1\n&end ! c\n", "&g\n x = 1\n$end\t\n", "&g\n x = 1\n/! c\n&h\n/\n"],
    )
    def test_a_blank_or_a_comment_may_follow_the_terminator(self, parser, source) -> None:
        """Test ``line_end_closed``: the rest of the terminator's line closes the group."""
        config = parser.parse(source)

        assert dict(config["G"]) == {"X": 1}
        assert str(config) == source

    def test_a_comment_line_after_a_group_is_free_text(self, parser) -> None:
        """Test that a ``!`` line between two groups is read, as any text there is.

        Lexed with the terminals of a body, it was a comment where no body could take it.
        """
        source = "&g\n x = 1\n/\n! between the two\n  ! and indented\n&h\n y = 2\n/\n! after them\n"
        config = parser.parse(source)

        assert dict(config) == {"G": {"X": 1}, "H": {"Y": 2}}
        assert str(config) == source


class TestAssignmentForms:
    """``key_value``, ``key_list``, ``key_null`` and the wrapped forms of the first two."""

    def test_a_single_value_is_a_scalar(self, parser) -> None:
        """Test ``key_value``: one value reads as the value, not as a list of one."""
        config = parser.parse("&L\nA = 1\n/\n")

        assert config["L"]["A"] == 1

    @pytest.mark.parametrize(
        "text",
        ["'a', 'b'", "'a','b'", "'a', \n'b'"],
    )
    def test_two_or_more_values_are_a_list(self, parser, text) -> None:
        """Test ``key_list``, whose second value may follow a separator or a ``line_break``.

        One value is a ``key_value``: a scalar and a list are different kinds of entry.
        """
        source = f"&L\nA = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["A"] == ["a", "b"]
        assert str(config) == source

    def test_a_key_with_nothing_after_the_equals_is_valueless(self, parser) -> None:
        """Test ``key_null``: the entry exists and its value is ``None``."""
        source = " &LIST\nTEST = \n /\n"
        config = parser.parse(source)

        assert dict(config) == {"LIST": {"TEST": None}}
        assert str(config) == source

    def test_a_value_may_start_on_the_line_after_its_equals(self, parser) -> None:
        """Test ``wrapped_value`` and ``wrapped_list``, which real files use for long lists.

        A key with nothing after it at all stays valueless: it swallows no later line.
        """
        source = "&L\n  files =\n      'a',\n      'b',\n  empty =\n  z = 1\n/\n"
        config = parser.parse(source)

        assert dict(config["L"]) == {"FILES": ["a", "b"], "EMPTY": None, "Z": 1}
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1 2 3", [1, 2, 3]),
            ("1  2   3", [1, 2, 3]),
            ("'ocn' 'atm' 'ice'", ["ocn", "atm", "ice"]),
            ("hello world", ["hello", "world"]),
            ("1 T", [1, True]),
            ("1 , 2 3", [1, 2, 3]),
            ("2*7 1", [7, 7, 1]),
        ],
    )
    def test_a_blank_may_part_two_values(self, parser, text, expected) -> None:
        """Test that whitespace alone separates values, as Fortran says it does.

        WW3's inputs are written this way throughout (``v = 1 2 3 4`` is four elements).
        """
        source = f"&L\nV = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["V"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1, , 3", [1, None, 3]),
            ("1,,3", [1, None, 3]),
            ("1, , , 4", [1, None, None, 4]),
            ("1, , 3, 4", [1, None, 3, 4]),
        ],
    )
    def test_a_list_may_skip_a_position(self, parser, text, expected) -> None:
        """Test that nothing between two separators leaves that element unset.

        gfortran keeps the variable's old value there, and with none it reads as null,
        unwritable.
        """
        source = f"&L\nV = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["V"] == expected
        assert str(config) == source

    def test_a_skipped_position_cannot_be_written(self, parser) -> None:
        """Test that the null is not a value: there is no text behind it to change."""
        config = parser.parse("&L\nV = 1, , 3\n/\n")

        with pytest.raises((TypeError, ValueError)):
            config["L"]["V"][1] = 9

        assert str(config) == "&L\nV = 1, , 3\n/\n"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (" V = , ,", [None, None]),
            ("V = , , ,", [None, None, None]),
            ("V=,,", [None, None]),
            ("V(2) = , ,", [None, None]),
            ("V = ,", None),
            ("A = 1, V = , ,", [None, None]),
        ],
    )
    def test_a_list_may_be_nothing_but_skipped_positions(self, parser, text, expected) -> None:
        """Test ``key_list`` with no value: as many nulls as commas, as f90nml reads them.

        The UM writes `` NUM_ALBCS = , ,``. One comma is a ``key_null`` and its trailing
        separator, the one null it means.
        """
        source = f"&L\n{text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["V"] == expected
        assert str(config) == source

    def test_a_list_of_nulls_cannot_be_written_but_can_be_deleted(self, parser) -> None:
        """Test that no position of ``v = , ,`` has text behind it to change.

        The key still goes as a whole, and so does its line.
        """
        source = "&L\n  a = 1\n  v = , ,\n/\n"
        config = parser.parse(source)

        with pytest.raises(ValueError, match="unset"):
            config["L"]["V"][0] = 9
        with pytest.raises(ValueError, match="unset"):
            config["L"]["V"] = [1, 2]
        assert str(config) == source

        del config["L"]["V"]
        assert str(config) == "&L\n  a = 1\n/\n"

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("&L\n a = 1, v = , ,\n b = 2\n/\n", "&L\n a = 1\n b = 2\n/\n"),
            ("&L\n a = 1, v = , ,\n/\n", "&L\n a = 1\n/\n"),
            ("&L\n a = 1, v = 1, ,\n/\n", "&L\n a = 1\n/\n"),
        ],
    )
    def test_a_list_ending_in_nulls_shares_its_line_like_any_assignment(self, parser, source, expected) -> None:
        """Test that deleting it leaves the line break, which is the line's, where it was.

        Read as a line of its own, it took the break with it, and joined the lines.
        """
        config = parser.parse(source)

        del config["L"]["V"]

        assert str(config) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("V = 1, ,", [1, None]),
            ("V = 1, , ,", [1, None, None]),
            ("V = 1 ,, ", [1, None]),
            ("V = 1, 2, ,", [1, 2, None]),
            ("V = 1, , 3, ,", [1, None, 3, None]),
            ("V = 2*1, ,", [1, 1, None]),
            ("V = 1, , ! one", [1, None]),
            ("V = 1, , B = 2", [1, None]),
            ("V = 1, , B(2) = 2", [1, None]),
            ("V = 1, , B%C = 2", [1, None]),
            ("V =\n 1, ,", [1, None]),
            ("V = 1,\n 2, ,", [1, 2, None]),
            ("V = 1, , /", [1, None]),
            ("V = 1,", 1),
        ],
    )
    def test_a_list_may_end_in_skipped_positions(self, parser, text, expected) -> None:
        """Test ``last_null``: each comma ends the position before it; ``1, ,`` holds two.

        f90nml writes ``[1, None]`` as ``v = 1, ,``. One comma is the line's own separator.
        """
        source = f"&L\n{text}\n/\n" if not text.endswith("/") else f"&L\n{text}\n"
        config = parser.parse(source)

        assert config["L"]["V"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("V = , 2", [None, 2]),
            ("V(1:3) = , , 3", [None, None, 3]),
            ("V=,2", [None, 2]),
            ("V = , 2, , 4", [None, 2, None, 4]),
            ("V = , 2 3", [None, 2, 3]),
            ("V = , 2, ,", [None, 2, None]),
            ("V = , 2*3", [None, 3, 3]),
            ("V = , 2, B = 3", [None, 2]),
        ],
    )
    def test_a_list_may_open_with_skipped_positions(self, parser, text, expected) -> None:
        """Test that the comma after the "=" ends a null, and a value may follow it.

        f90nml writes ``[None, 2]`` as ``v = , 2``.
        """
        source = f"&L\n{text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["V"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("V = 1, ,\n 3", {"V": [1, None, 3]}),
            ("V = 1850, 2014, , ,\n , , ,", {"V": [1850, 2014, *[None] * 5]}),
            ("V = 1, ,\n , 3", {"V": [1, None, None, 3]}),
            ("V = 1, ,\n , B = 2", {"V": [1, None, None], "B": 2}),
            ("V = 1, , ! one\n , B = 2", {"V": [1, None, None], "B": 2}),
            ("V = 1, ,\n 3, ,\n 'a'", {"V": [1, None, 3, None, "a"]}),
            ("V = 1,,\n3", {"V": [1, None, 3]}),
            ("V = 1, , ! one\n 3", {"V": [1, None, 3]}),
            ("V = 1, ,\r\n 3", {"V": [1, None, 3]}),
            ("V = , ,\n 3", {"V": [None, None, 3]}),
            ("V = ,\n 3", {"V": [None, 3]}),
            ("V = , ,\n , 3", {"V": [None, None, None, 3]}),
        ],
    )
    def test_a_run_of_nulls_ending_a_line_goes_on_to_the_next(self, parser, text, expected) -> None:
        """Test that each comma is one position more, on whichever line, as f90nml reads it.

        f90nml wraps a long list at its nulls, and reads a comma opening a line as a null.
        """
        source = f"&L\n{text}\n/\n"
        config = parser.parse(source)

        assert dict(config["L"]) == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("V(1:4) = , ,\n , ,", {"V": [None] * 4}),
            ("V = , , ! two\n , ,\n ,", {"V": [None] * 5}),
            ("V = , ,\n , B = 2", {"V": [None] * 3, "B": 2}),
            ("V = , ,\r\n , ,", {"V": [None] * 4}),
        ],
    )
    def test_a_list_of_nulls_goes_on_to_a_line_a_comma_opens(self, parser, text, expected) -> None:
        """Test that each comma is one null more, on whichever line, as f90nml reads it.

        The UM writes a long list of nulls over lines of commas alone.
        """
        source = f"&L\n{text}\n/\n"
        config = parser.parse(source)

        assert dict(config["L"]) == expected
        assert str(config) == source

    @pytest.mark.parametrize("text", ["v(1:4) = , ,\n , ,", "v = 1, ,\n 3", "v = , ,\n 3", "v = 1, ,\n , , ,"])
    def test_a_list_of_nulls_over_several_lines_is_deleted_whole(self, parser, text) -> None:
        """Test that its lines go with it, and the lines around it stay."""
        config = parser.parse(f"&L\n a = 1\n {text}\n b = 2\n/\n")

        del config["L"]["V"]

        assert str(config) == "&L\n a = 1\n b = 2\n/\n"

    def test_a_list_ending_in_nulls_is_written_where_it_has_values(self, parser) -> None:
        """Test that its value is rewritten in place, and its nulls cannot be written."""
        config = parser.parse("&L\n  v = 1, ,\n/\n")

        config["L"]["V"][0] = 5
        with pytest.raises(ValueError, match="unset"):
            config["L"]["V"][1] = 9

        assert str(config) == "&L\n  v = 5, ,\n/\n"

    @pytest.mark.parametrize(
        ("source", "position", "written"),
        [
            ("&L\n  v = , 2\n/\n", 1, "&L\n  v = , 5\n/\n"),
            ("&L\n  v = 1, ,\n  3\n/\n", 2, "&L\n  v = 1, ,\n  5\n/\n"),
        ],
    )
    def test_a_value_after_nulls_is_written_in_place(self, parser, source, position, written) -> None:
        """Test that the value after the nulls is rewritten, and a null cannot be."""
        config = parser.parse(source)

        config["L"]["V"][position] = 5
        with pytest.raises(ValueError, match="unset"):
            config["L"]["V"][position - 1] = 9

        assert str(config) == written

    def test_two_assignments_on_a_line_need_no_comma(self, parser) -> None:
        """Test that a blank between values does not swallow the key that follows.

        A lookahead on the bare word keeps ``b`` from being read as a value of ``a``.
        """
        source = "&L\nA = 1 B = 2\n/\n"
        config = parser.parse(source)

        assert dict(config["L"]) == {"A": 1, "B": 2}
        assert str(config) == source

    def test_a_list_continues_across_lines(self, parser) -> None:
        """Test ``line_break``: a separator and a newline carry a list to the next line."""
        source = "&LIST\nTEST='a', \n'b', \n'c'\n/\n"
        config = parser.parse(source)

        assert config["LIST"]["TEST"] == ["a", "b", "c"]
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (" x = 1.0\n ,   3.0    , 4*1.0", [1.0, 3.0, 1.0, 1.0, 1.0, 1.0]),
            (" x = 1\n , 2\n , 3", [1, 2, 3]),
            (" x = 1 ! one\n , 2", [1, 2]),
            (" x =\n  1\n , 2", [1, 2]),
            (" x = 1\n , , 3", [1, None, 3]),
            (" x = 1,\n , 3", [1, None, 3]),
        ],
    )
    def test_a_continuation_line_may_open_with_the_separator(self, parser, text, expected) -> None:
        """Test the second ``line_break``: the comma may begin the next line instead.

        pft_params.nml writes ``x = 1.0`` above `` ,   3.0    , 4*1.0``. A comma at both
        ends of the break skips a position, as f90nml reads it.
        """
        source = f"&L\n{text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["X"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (" x = 1,\r\n  2", [1, 2]),
            (" x = 1 ,\r\n  2", [1, 2]),
            (" x = 1, ! one\r\n  2", [1, 2]),
            (" x = 1\r\n  , 2", [1, 2]),
            (" x = 1 \r\n  , 2", [1, 2]),
            (" x =\r\n  1", 1),
            (" x = 1, ,", [1, None]),
        ],
    )
    def test_a_line_break_of_two_characters_carries_a_list_on_too(self, parser, text, expected) -> None:
        """Test that the terminals looking ahead for the next line see past a ``\\r``.

        A file written on Windows ends its lines with ``\\r\\n``.
        """
        source = f"&L\r\n{text}\r\n/\r\n"
        config = parser.parse(source)

        assert config["L"]["X"] == expected
        assert str(config) == source


class TestSeveralPerLine:
    """``nml_line``: several assignments on a line, and the optional trailing separator."""

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ("VAR1=1, VAR2=2", {"VAR1": 1, "VAR2": 2}),
            ("VAR1=1, VAR2=2, VAR3=3", {"VAR1": 1, "VAR2": 2, "VAR3": 3}),
            ("VAR1=1, 2, VAR2=3", {"VAR1": [1, 2], "VAR2": 3}),
            ("VAR1=1, VAR2=2, 3", {"VAR1": 1, "VAR2": [2, 3]}),
            ("VAR1=1, 2, VAR2=3, 4", {"VAR1": [1, 2], "VAR2": [3, 4]}),
        ],
    )
    def test_where_one_assignment_ends_and_the_next_begins(self, parser, body, expected) -> None:
        """Test that a comma continues a list until a key and an "=" say otherwise.

        The separator between assignments and between list values is the same character.
        """
        source = f"&LIST\n{body}\n/\n"
        config = parser.parse(source)

        assert dict(config["LIST"]) == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ("TEST='a',", {"TEST": "a"}),
            ("TEST='a' , ", {"TEST": "a"}),
            ("TEST='a','b',", {"TEST": ["a", "b"]}),
            ("VAR1=1, VAR2=2,", {"VAR1": 1, "VAR2": 2}),
        ],
    )
    def test_a_line_may_end_with_a_separator(self, parser, body, expected) -> None:
        """Test the ``ws* separator`` that closes a line, which files write freely."""
        source = f"&LIST\n{body}\n/\n"
        config = parser.parse(source)

        assert dict(config["LIST"]) == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ("    days_per_year  = 365\n  , year_init      = 0001", {"DAYS_PER_YEAR": 365, "YEAR_INIT": 1}),
            ("  a = 1 ! one\n  , b = 2 ! two\n  , c = 3", {"A": 1, "B": 2, "C": 3}),
            ("  a = 1, 2\n  , b = 'x', c = 3", {"A": [1, 2], "B": "x", "C": 3}),
            ("  a = 1\n  ,b = 2,", {"A": 1, "B": 2}),
        ],
    )
    def test_the_separator_may_open_the_line_of_the_next_assignment(self, parser, body, expected) -> None:
        """Test that a comma starting a line parts the assignment below from the one above.

        CICE writes its namelists this way: ``  , year_init      = 0001``.
        """
        source = f"&setup_nml\n{body}\n/\n"
        config = parser.parse(source)

        assert dict(config["SETUP_NML"]) == expected
        assert str(config) == source

    def test_a_line_opening_with_the_separator_is_edited_in_place(self, parser) -> None:
        """Test that the value after the comma is rewritten, and nothing else."""
        source = "&setup_nml\n    days_per_year  = 365\n  , year_init      = 0001\n/\n"
        config = parser.parse(source)

        config["SETUP_NML"]["YEAR_INIT"] = 2000
        config["SETUP_NML"]["DAYS_PER_YEAR"] = 360

        assert str(config) == "&setup_nml\n    days_per_year  = 360\n  , year_init      = 2000\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("DAYS_PER_YEAR", "&setup_nml\n year_init      = 0001\n  , istep0 = 0\n/\n"),
            ("YEAR_INIT", "&setup_nml\n    days_per_year  = 365\n  , istep0 = 0\n/\n"),
            ("ISTEP0", "&setup_nml\n    days_per_year  = 365\n  , year_init      = 0001\n  ,/\n"),
        ],
    )
    def test_an_assignment_after_a_line_closed_by_the_separator_is_deleted(self, parser, key, expected) -> None:
        """Test that deleting any assignment of a CICE group leaves text that parses.

        Left in the line above, the comma would stand between two line breaks.
        """
        config = parser.parse("&setup_nml\n    days_per_year  = 365\n  , year_init      = 0001\n  , istep0 = 0\n/\n")

        del config["SETUP_NML"][key]

        assert str(config) == expected
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_comma_alone_on_its_line_ends_the_line_above(self, parser) -> None:
        """Test that the line break after such a comma goes with the assignment deleted.

        Read as an empty line of the group, it stayed behind as a blank line.
        """
        config = parser.parse("&g\n x = 1\n  ,\n y = 2\n z = 3\n/\n")

        del config["G"]["X"]

        assert str(config) == "&g\n y = 2\n z = 3\n/\n"

    def test_the_assignments_of_a_line_are_a_repetition(self, parser) -> None:
        """Test that no rule ends by calling itself, as a rule for "one more" would.

        The reconstructor matches a line's children against its rule, and over such a rule
        took 8 s to write a line of 800 assignments back, where a repetition takes 1 s.
        """
        rules = compile_grammar(parser.grammar, parser.algorithm).lark.rules

        assert [rule for rule in rules if rule.expansion and rule.expansion[-1] == rule.origin] == []

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            (FIRST_COMMA_GROUP, {"HISTFREQ": ["d", "m"], "HIST_AVG": True}),
            ("&setup_nml, a = 1 /\n", {"A": 1}),
            ("&setup_nml\n  ,\n  a = 1\n/\n", {"A": 1}),
            ("&setup_nml\n! history\n  , a = 1\n/\n", {"A": 1}),
            ("&setup_nml ! h\n\n! c\n  \n  , a = 1\n/\n", {"A": 1}),
            ("&setup_nml\r\n! c\r\n\r\n  , a = 1\r\n/\r\n", {"A": 1}),
        ],
    )
    def test_the_separator_may_open_the_line_of_the_first_assignment(self, parser, source, expected) -> None:
        """Test that a comma may come before the first assignment of a group too.

        The CICE history namelists formatted by f90nml open every group so.
        """
        config = parser.parse(source)

        assert dict(config["SETUP_NML"]) == expected
        assert str(config) == source

    def test_the_line_a_comma_opening_a_group_starts_is_edited_in_place(self, parser) -> None:
        """Test that the values after the comma are rewritten, and nothing else."""
        config = parser.parse(FIRST_COMMA_GROUP)

        config["SETUP_NML"]["HISTFREQ"] = ["d", "m", "y"]
        config["SETUP_NML"]["HIST_AVG"] = False

        assert str(config) == "&setup_nml\n  , histfreq = 'd', 'm', 'y'\n  , hist_avg = .false.\n/\n"

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("HISTFREQ", "&setup_nml\n  , hist_avg = .true.\n/\n"),
            ("HIST_AVG", "&setup_nml\n  , histfreq = 'd', 'm'\n  ,/\n"),
        ],
    )
    def test_the_comma_opening_a_group_stays_when_an_assignment_is_deleted(self, parser, key, expected) -> None:
        """Test that it belongs to the group, so it opens the next assignment's line."""
        config = parser.parse(FIRST_COMMA_GROUP)

        del config["SETUP_NML"][key]

        assert str(config) == expected
        assert dict(parser.parse(str(config))) == dict(config)

    def test_the_lines_above_the_comma_opening_a_group_stay_when_its_assignment_is_deleted(self, parser) -> None:
        """Test that the comment and blank lines between the name and the comma stay too.

        Fortran skips them, and a comment there is what a person adds to a CICE namelist.
        """
        config = parser.parse("&setup_nml\n! history\n\n  , histfreq = 'd'\n/\n")

        del config["SETUP_NML"]["HISTFREQ"]

        assert str(config) == "&setup_nml\n! history\n\n  ,/\n"

    def test_a_comma_at_both_ends_of_a_line_break_does_not_part_two_assignments(self, parser) -> None:
        """Test that ``a = 1,`` above ``, b = 2`` is refused, as before CICE's form."""
        with pytest.raises(UnexpectedInput):
            parser.parse("&g\n a = 1,\n , b = 2\n/\n")

    def test_a_comma_before_an_assignment_joins_it_to_the_line(self, parser) -> None:
        """Test that deleting the last assignments of a line keeps its line break.

        Ending the line at a comma reads the same text, and Lark once chose it by order.
        """
        config = parser.parse("&g\n a = 1,\n b = 1, c = 2, d = 3 ,\n/")
        del config["G"]["C"]
        del config["G"]["D"]

        assert str(config) == "&g\n a = 1,\n b = 1 ,\n/"

    @pytest.mark.parametrize(
        ("source", "keys", "written"),
        [
            pytest.param("&g\n b = 1 , c = 2 , d = 3\n/", ["B"], "&g\n c = 2 , d = 3\n/", id="first"),
            pytest.param("&g\n b = 1 , c = 2 , d = 3\n/", ["D"], "&g\n b = 1 , c = 2\n/", id="last"),
            pytest.param("&g\n a = 1,\n b = 1 , c = 2, d = 3\n/", ["C", "D"], "&g\n a = 1,\n b = 1\n/", id="two"),
            pytest.param("&g\n x = 1,\n z = , y = 2, w = 3\n/", ["Z"], "&g\n x = 1,\n y = 2, w = 3\n/", id="null"),
            pytest.param("&g\n x = 1 , v = , ,\n/", ["V"], "&g\n x = 1\n/", id="nulls"),
            pytest.param("&g\n x = 1 , a = 2\n  , b = 3\n/", ["A"], "&g\n x = 1\n  , b = 3\n/", id="cice"),
        ],
    )
    def test_a_blank_before_a_joining_comma_goes_with_it(self, parser, source, keys, written) -> None:
        """Test that deleting an assignment beside the comma leaves a line that is written.

        The blank is the line's, and was left at an end of it, where nothing derives it.
        """
        config = parser.parse(source)
        for key in keys:
            del config["G"][key]

        assert str(config) == written
        assert dict(parser.parse(written)["G"]) == dict(config["G"])

    def test_a_blank_before_a_joining_comma_goes_with_a_derived_type(self, parser) -> None:
        """Test that the blank goes when the type goes with its last component."""
        config = parser.parse("&g\n x = 1 , a%b = 2\n/")

        del config["G"]["A"]["B"]

        assert str(config) == "&g\n x = 1\n/"

    @pytest.mark.parametrize(
        ("source", "written"),
        [
            pytest.param("&g\n y =  z = 1\n/", "&g\n  z = 1\n/", id="assignment"),
            pytest.param("&g\n y =  z%c = 1\n/", "&g\n  z%c = 1\n/", id="derived-type"),
        ],
    )
    def test_a_blank_after_a_valueless_assignment_is_what_follows(self, parser, source, written) -> None:
        """Test that the blank stays with the next assignment when ``Y`` goes or is filled.

        Lark put it in either node, so a deletion took it, or a value could not go in.
        """
        deleted = parser.parse(source)
        del deleted["G"]["Y"]
        filled = parser.parse(source)
        filled["G"]["Y"] = 5

        assert str(deleted) == written
        assert str(filled) == source.replace("y =", "y = 5")

    def test_the_blanks_before_two_joining_commas_are_all_kept(self, parser) -> None:
        """Test that deleting what stood between two commas leaves the blanks of both.

        A comma takes any number of blanks before it: taking one at most, it lost one here.
        """
        config = parser.parse("&g\n x = 'a' , y=  , z = 1\n/")

        del config["G"]["Y"]

        assert str(config) == "&g\n x = 'a'   , z = 1\n/"

    @pytest.mark.parametrize(
        ("source", "key", "written"),
        [
            pytest.param("&g\n a = 1 b = 2\n/\n", "B", "&g\n a = 1\n/\n", id="before-the-slash"),
            pytest.param("&g\n a = .true. b = 2\n c = 3\n/\n", "B", "&g\n a = .true.\n c = 3\n/\n", id="before-a-line"),
            pytest.param("&g\n a = .true. b = 2\n ,c = 3\n/\n", "B", "&g\n a = .true.\n ,c = 3\n/\n", id="cice-comma"),
            pytest.param(
                "&g\n a = .true. b = 2 ! two\n c = 3\n/\n",
                "B",
                "&g\n a = .true. ! two\n c = 3\n/\n",
                id="the-comment-stays-on-its-line",
            ),
            pytest.param(
                "&g\n a = .true., b = 2 c = 3\n d = 4\n/\n",
                "C",
                "&g\n a = .true., b = 2\n d = 4\n/\n",
                id="after-a-joined-line",
            ),
            pytest.param(
                "&g\n a = .true. b = 2,c = 3\n/\n", "B", "&g\n a = .true.,c = 3\n/\n", id="joined-to-what-follows"
            ),
            pytest.param(
                "&g\n x = 0 c = 3\n x = 5\n a = 1 b = 2, c = 3\n/\n",
                "B",
                "&g\n x = 0 c = 3\n x = 5\n a = 1, c = 3\n/\n",
                id="not-to-a-line-above-of-the-same-shape",
            ),
            pytest.param(
                "&g\nc = 3\n a = .true. b = 2,c = 3\n/\n",
                "B",
                "&g\nc = 3\n a = .true.,c = 3\n/\n",
                id="nor-to-the-first-line-of-that-shape",
            ),
            pytest.param(
                "&g\n a = 1, , b = 2,c = 3\n/\n", "B", "&g\n a = 1, ,c = 3\n/\n", id="after-a-skipped-position"
            ),
        ],
    )
    def test_an_assignment_parted_from_the_line_above_by_a_blank_alone_is_deleted(
        self, parser, source, key, written
    ) -> None:
        """Test that the line before keeps the rest of the line, its line break included.

        Pruned with the assignment, it ran the next line on, as ``.true.c = 3``, unread.
        """
        config = parser.parse(source)

        del config["G"][key]

        assert str(config) == written
        assert dict(parser.parse(written)) == dict(config)

    def test_the_last_component_of_a_derived_type_parted_by_a_blank_alone_is_deleted(self, parser) -> None:
        """Test that the line before keeps the rest of the line the derived type led.

        Its wrappers were pruned with the line, which ran on as ``.true.c = 3``, unread.
        """
        config = parser.parse("&g\n a = .true. b%x = 2\n ,c = 3\n/\n")

        del config["G"]["B"]["X"]

        assert str(config) == "&g\n a = .true.\n ,c = 3\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_the_line_an_assignment_joined_is_deleted_after_it(self, parser) -> None:
        """Test that the assignment the line went to can be deleted in turn."""
        config = parser.parse("&g\n a = 1 b = 2\n c = 3\n/\n")

        del config["G"]["B"]
        del config["G"]["A"]

        assert str(config) == "&g\n c = 3\n/\n"

    @pytest.mark.parametrize(
        ("source", "path", "written"),
        [
            pytest.param("a = .true.,b = 1,,c = .false.", ["B"], "a = .true.,c = .false.", id="a-line-before"),
            pytest.param("a = .true. ,b = 1, , ,c = .true.", ["B"], "a = .true.,c = .true.", id="a-blank-before"),
            pytest.param("a = 'x' ,b = 2, ,c = 3", ["B"], "a = 'x',c = 3", id="a-string-before"),
            pytest.param("x = .true. b = 1,,c = .false.", ["B"], "x = .true.,c = .false.", id="no-line-before"),
            pytest.param("k = .true. b = 1,, c = 2 d = 3", ["B"], "k = .true. c = 2 d = 3", id="a-blank-after"),
            pytest.param(
                "a = .true.,b = 1,,c = .false. d = 1", ["B"], "a = .true.,c = .false. d = 1", id="no-line-after"
            ),
            pytest.param(
                "k = .true. b = 1, ,,c = 1, , ,d = 1, 2,",
                ["B"],
                "k = .true. c = 1, , ,d = 1, 2,",
                id="neither-has-a-line",
            ),
            pytest.param("a = .true., b = 1, ,\n ,c = .false.", ["B"], "a = .true.,c = .false.", id="nulls-on-lines"),
            pytest.param(
                "t3%c = .true. ,k = 1, , ,t5%c = .true.", ["K"], "t3%c = .true.,t5%c = .true.", id="derived-types"
            ),
            pytest.param("a = .true.,t%c = 1,,d = .false.", ["T", "C"], "a = .true.,d = .false.", id="a-component"),
            pytest.param("a = 1,,b = 2,,c = 3", ["B"], "a = 1,,c = 3", id="after-a-skipped-position"),
        ],
    )
    def test_an_assignment_ending_in_a_skipped_position_is_deleted(self, parser, source, path, written) -> None:
        """Test that what its last null's comma parted from the line before stays parted.

        The comma went with the assignment, which left ``.true.c = .false.``, unread.
        """
        config = parser.parse(f"&g\n {source}\n/\n")
        holder = config["G"]
        for key in path[:-1]:
            holder = holder[key]

        del holder[path[-1]]

        assert str(config) == f"&g\n {written}\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("line", "key", "written"),
        [
            pytest.param("! note", "X", "&g\n k = .true.! note\n c = 3\n/\n", id="a-comment-line"),
            pytest.param("", "X", "&g\n k = .true.\n c = 3\n/\n", id="a-blank-line"),
            pytest.param("! note", "T", "&g\n k = .true.! note\n c = 3\n/\n", id="after-a-derived-type"),
        ],
    )
    def test_an_assignment_ending_in_a_skipped_position_before_a_line_of_no_entry_is_deleted(
        self, parser, line, key, written
    ) -> None:
        """Test that an assignment a comment or blank line now follows can be deleted.

        Deleting ``b`` leaves that line after ``x = 1,,``, and deleting ``x`` too gave it
        the line before, which the grammar cannot derive, so every ``str`` raised.
        """
        variable = "t%x" if key == "T" else "x"
        config = parser.parse(f"&g\n k = .true. {variable} = 1,,b = 2\n{line}\n c = 3\n/\n")

        del config["G"]["B"]
        del config["G"][key]

        assert str(config) == written
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            pytest.param("a = (1.0, 2.0)b = 2", {"A": 1 + 2j, "B": 2}, id="after-a-bracket"),
            pytest.param("a = 3*b = 2", {"A": [None, None, None], "B": 2}, id="after-a-repeat-count"),
            pytest.param("a =b = 2", {"A": None, "B": 2}, id="after-an-equals-sign"),
        ],
    )
    def test_an_assignment_may_run_on_from_what_gfortran_parts_from_it(self, parser, body, expected) -> None:
        """Test that a key with nothing before it stays one where gfortran reads it as one.

        gfortran 13.3 reads each of these as this does, and each is written back whole.
        """
        source = f"&g\n {body}\n/\n"
        config = parser.parse(source)

        assert dict(config["G"]) == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("body", "written"),
        [
            pytest.param("a = 'x' b = (1.0, 2.0)c = 3", "a = 'x' c = 3", id="after-a-bracket"),
            pytest.param("a = 'x' b = 3*c = 3", "a = 'x' c = 3", id="after-a-repeat-count"),
            pytest.param("a = 1. b =c = 3", "a = 1. c = 3", id="after-an-equals-sign"),
        ],
    )
    def test_a_key_a_deletion_leaves_after_a_value_is_written_apart_from_it(self, parser, body, written) -> None:
        """Test that a key with nothing before it gets a blank where its entry's went.

        ``c`` right after ``'x'`` or ``1.`` is refused, so it was written back unreadable.
        """
        config = parser.parse(f"&g\n {body}\n/\n")

        del config["G"]["B"]

        assert str(config) == f"&g\n {written}\n/\n"
        assert dict(parser.parse(str(config))["G"]) == dict(config["G"])

    def test_a_key_after_a_null_given_a_value_is_written_apart_from_it(self, parser) -> None:
        """Test that a key with nothing before it is set apart from a value a null takes."""
        config = parser.parse("&g\n a =b = 2\n/\n")

        config["G"]["A"] = "x"

        assert str(config) == '&g\n a = "x" b = 2\n/\n'
        assert dict(parser.parse(str(config))["G"]) == {"A": "x", "B": 2}


class TestDerivedTypes:
    """``key_derived`` and ``dtype_body``: ``a%b = 1`` is block ``a`` holding ``b = 1``."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("&L\nA%B = 1\n/\n", {"A": {"B": 1}}),
            ("&L\nA%B%C = 2\n/\n", {"A": {"B": {"C": 2}}}),
            ("&L\nA%B = 1, 2, 3\n/\n", {"A": {"B": [1, 2, 3]}}),
            ("&L\nA%B =\n/\n", {"A": {"B": None}}),
            ("&L\n  filename%met = 'x'\n/\n", {"FILENAME": {"MET": "x"}}),
        ],
    )
    def test_a_component_assignment_reads_as_a_nested_block(self, parser, text, expected) -> None:
        """Test that the key_block machinery is reused, so nesting comes for free."""
        config = parser.parse(text)

        assert dict(config)["L"] == expected
        assert str(config) == text

    def test_the_components_of_one_type_merge_wherever_their_lines_are(self, parser) -> None:
        """Test that components merge into one key rather than the last one winning.

        Each line is its own entry under one key; without merging only the last survives.
        """
        text = "&L\n  filename%met = 'x'\n  z = 1\n  filename%out = 'y'\n/\n"
        config = parser.parse(text)

        assert dict(config["L"]) == {"FILENAME": {"MET": "x", "OUT": "y"}, "Z": 1}
        assert str(config) == text

    def test_a_body_holds_exactly_one_assignment(self, parser) -> None:
        """Test that a derived type does not swallow the lines that follow it.

        A greedy ``block`` would mis-nest the next lines and cost an order of magnitude.
        """
        text = "&L\n  a%b = 1\n  c = 2\n  d = 3\n/\n"
        config = parser.parse(text)

        assert dict(config["L"]) == {"A": {"B": 1}, "C": 2, "D": 3}
        assert str(config) == text

    def test_a_key_used_as_both_value_and_block_is_refused(self, parser) -> None:
        """Test that a key assigned a value and also used as a block raises.

        Merging would build a block around the value node and drop the value with no error.
        """
        with pytest.raises(ValueError):
            parser.parse("&L\n  a = 1\n  a%b = 2\n/\n")


class TestArrayQualifiers:
    """``index`` and ``INDEX_SPEC``: the ``(3)`` of ``v(3) = 1``."""

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            (["v(1) = 1", "v(2) = 2"], [1, 2]),
            (["v(1:4) = 1,2,3,4"], [1, 2, 3, 4]),
            (["v(1:7:2) = 1, 3, 5, 7"], [1, None, 3, None, 5, None, 7]),
            (["v(0:3) = 1, 2, 3, 4"], [1, 2, 3, 4]),
            (["v(-2:2) = 1, 2, 3, 4, 5"], [1, 2, 3, 4, 5]),
            (["v(2) = 2", "v(4) = 4", "v(3) = 3", "v(1) = 1"], [1, 2, 3, 4]),
            (["v(1:) = 1,2,3,4"], [1, 2, 3, 4]),
            (["v(:4) = 1,2,3,4"], [1, 2, 3, 4]),
            (["v(1) = 1", "v(4) = 4"], [1, None, None, 4]),
            (["v(1) = 1"], [1]),
            (["v(2) = 2", "v = 1"], [1, 2]),
            (["v = 1", "v(2) = 2"], [1, 2]),
        ],
    )
    def test_indexed_assignments_make_up_one_array(self, parser, lines, expected) -> None:
        """Test that the entries are gathered rather than overwriting each other.

        A position no entry writes reads as null; an unqualified entry starts at one.
        """
        source = "&L\n" + "".join(f"{line}\n" for line in lines) + "/\n"
        config = parser.parse(source)

        assert config["L"]["V"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("n_aero(1) = 1, 2, 3", [1, 2, 3]),
            ("n_aero(3) = 1, 2, 3", [1, 2, 3]),
            ("n_aero(2) = 2*7", [7, 7]),
        ],
    )
    def test_a_single_position_says_where_the_values_start(self, parser, line, expected) -> None:
        """Test that ``v(3) = 1, 2, 3`` fills three positions from the third.

        A qualifier says where the values begin, not how many: reading it as one raised.
        """
        source = f"&L\n  {line}\n/\n"
        config = parser.parse(source)

        assert config["L"]["N_AERO"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            (["x = 1, 2", "x = 3"], [3, 2]),
            (["x = 1, 2, 3", "x = 9"], [9, 2, 3]),
            (["x = 1, 2, 3", "x = 8, 9"], [8, 9, 3]),
            (["x = 3*7", "x = 1"], [1, 7, 7]),
            # A later entry at least as long covers every position, so it simply wins.
            (["x = 1", "x = 2"], 2),
            (["x = 1, 2", "x = 3, 4, 5"], [3, 4, 5]),
        ],
    )
    def test_an_unqualified_reassignment_overlays_what_is_there(self, parser, lines, expected) -> None:
        """Test that a second assignment writes from position one and leaves the rest.

        ``x = 1, 2`` then ``x = 3`` is ``[3, 2]``; the scalar ``3`` dropped an element.
        """
        source = "&L\n" + "".join(f"  {line}\n" for line in lines) + "/\n"
        config = parser.parse(source)

        assert config["L"]["X"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            ([" v (1) = 0.1"], [0.1]),
            (["v (1) = 1", "v  (2)= 2"], [1, 2]),
            (["v\t(2:3) = 2, 3", "v(1) = 1"], [1, 2, 3]),
        ],
    )
    def test_a_blank_may_come_before_the_qualifier(self, parser, lines, expected) -> None:
        """Test the ``ws index eq`` of ``_lhs``: the entries are still gathered as one."""
        source = "&L\n" + "".join(f"{line}\n" for line in lines) + "/\n"
        config = parser.parse(source)

        assert config["L"]["V"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("a (1)%b = 1", {"A(1)": {"B": 1}}),
            ("v (1) =", {"V": [None]}),
            ("v (1) =\n 5", {"V": [5]}),
            ("v (1) =\n 5, 6", {"V": [5, 6]}),
        ],
    )
    def test_a_blank_may_come_before_the_qualifier_in_any_assignment(self, parser, text, expected) -> None:
        """Test that a derived, valueless or wrapped entry takes the same blank too."""
        source = f"&L\n{text}\n/\n"
        config = parser.parse(source)

        assert config["L"] == expected
        assert str(config) == source

    def test_a_qualifier_after_a_blank_on_a_derived_type_component(self, parser) -> None:
        """Test the pft_params.nml line, with a blank after the ``%`` and before the ``(``.

        Its value is edited in place, and a new component copies it without the qualifier.
        """
        source = "&L\n vegin% canst1   (            1 ) =    1.0000000E-01\n/\n"
        config = parser.parse(source)
        assert dict(config) == {"L": {"VEGIN": {"CANST1": [0.1]}}}
        assert str(config) == source

        config["L"]["VEGIN"]["CANST1"][0] = 0.2
        config["L"]["VEGIN"]["NEW"] = 0.3

        assert str(config) == "&L\n vegin% canst1   (            1 ) =    2.0E-01\n vegin% NEW =    3.0E-01\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_valueless_assignment_may_carry_one(self, parser) -> None:
        """Test that a qualified null sets one position of the array the others fill in."""
        source = "&L\n  v(2) = 3\n  v(1) =\n/\n"
        config = parser.parse(source)

        assert config["L"]["V"] == [None, 3]
        assert str(config) == source

    @pytest.mark.parametrize(
        ("lines", "keys"),
        [
            (["v(1,1) = 1", "v(3,3) = 2"], ["V(1,1)", "V(3,3)"]),
            (["a(1)%b = 1", "a(2)%b = 2"], ["A(1)", "A(2)"]),
        ],
    )
    def test_a_shape_this_does_not_model_stays_in_the_key(self, parser, lines, keys) -> None:
        """Test that a multidimensional index and an indexed derived type keep their text.

        Else two of them would read as one key, dropping all but the last with no error.
        """
        source = "&L\n" + "".join(f"{line}\n" for line in lines) + "/\n"
        config = parser.parse(source)

        assert list(config["L"]) == keys
        assert str(config) == source

    @pytest.mark.parametrize("qualifier", ["(1:2:3:4)", "(+)", "(1:3:0)"])
    def test_a_qualifier_naming_no_positions_stays_in_the_key(self, parser, qualifier) -> None:
        """Test that too many bounds, a non-numeric bound and a zero stride are not guessed.

        Each describes no set of positions, so there is nothing to gather the values into.
        """
        source = f"&L\n  v{qualifier} = 1\n/\n"
        config = parser.parse(source)

        assert list(config["L"]) == [f"V{qualifier}"]
        assert str(config) == source

    @pytest.mark.parametrize(("qualifier", "key"), [("( )", "V( )"), ("(1,2)", "V(1,2)")])
    def test_a_valueless_entry_keeps_a_qualifier_it_cannot_place(self, parser, qualifier, key) -> None:
        """Test that the rule holds whether or not the assignment has a value."""
        source = f"&L\n  v{qualifier} =\n/\n"
        config = parser.parse(source)

        assert dict(config["L"]) == {key: None}
        assert str(config) == source


class TestANullLeavesAnEarlierValue:
    """``null_values``: a null value leaves a variable as an earlier assignment set it."""

    def test_the_parser_declares_it(self, parser) -> None:
        """Test that the namelist overrides the default, under which a later entry wins."""
        assert parser.null_values == "keep"

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            pytest.param("x = 1\nx =", 1, id="valueless"),
            pytest.param("x = 1\nx = ,", 1, id="valueless-then-comma"),
            pytest.param("v = 1, 2, 3\nv =", [1, 2, 3], id="valueless-over-a-list"),
            pytest.param("v = 1, 2, 3\nv = 4, , 6", [4, 2, 6], id="skipped"),
            pytest.param("v = 1, 2, 3\nv = 2*", [1, 2, 3], id="null-repeat"),
            pytest.param("v = 1, 2\nv = 2*", [1, 2], id="null-repeat-as-long"),
            pytest.param("v = 1, 2, 3\nv = 2*, 9", [1, 2, 9], id="null-repeat-then-value"),
            pytest.param("v = 1, 2, 3\nv = , ,", [1, 2, 3], id="nothing-but-skipped"),
            pytest.param("v = 1, 2, 3\nv = 4, ,", [4, 2, 3], id="ending-in-nulls"),
            pytest.param("v = 1, 2, 3\nv = , 5", [1, 5, 3], id="nulls-before-a-value"),
            pytest.param("v = 1, 2, 3\nv = 7, ,\n 9", [7, 2, 9], id="nulls-ending-a-line"),
            pytest.param("v(1) = 1\nv(2) = 2\nv(1) =", [1, 2], id="qualified-valueless"),
            pytest.param("v = 1, 2, 3\nv(2:3) = , 9", [1, 2, 9], id="qualified-skipped"),
            pytest.param("v = 1, 2\nv = 3*", [1, 2, None], id="past-the-values-held"),
            pytest.param("x =\nx = 1", 1, id="null-first"),
        ],
    )
    def test_each_null_keeps_what_an_earlier_assignment_wrote(self, parser, body, expected) -> None:
        """Test each way to write a null over an earlier assignment, as gfortran reads it.

        A position no earlier assignment wrote is still a null.
        """
        source = f"&g\n{body}\n/\n"
        config = parser.parse(source)

        assert list(config["g"].values()) == [expected]
        assert str(config) == source

    def test_a_component_of_a_derived_type_keeps_its_value_too(self, parser) -> None:
        """Test that the blocks merged from a type's lines read their nulls the same way."""
        config = parser.parse("&g\n  a%b = 1, 2\n  a%c = 3\n  a%b = , 5\n/\n")

        assert config["g"]["a"] == {"B": [1, 5], "C": 3}

    def test_another_occurrence_of_the_group_keeps_nothing(self, parser) -> None:
        """Test that each group a ``READ`` reads is a configuration of its own."""
        config = parser.parse("&g\n  x = 1\n/\n&g\n  x =\n/\n")

        assert [group["x"] for group in config["g"]] == [1, None]

    @pytest.mark.parametrize(
        ("body", "edit", "written", "expected"),
        [
            pytest.param("v = 1, 2, 3\n v = 2*", (0, 5), "v = 5, 2, 3\n v = 2*", [5, 2, 3], id="null-repeat-first"),
            pytest.param("v = 1, 2, 3\n v = 2*", (2, 9), "v = 1, 2, 9\n v = 2*", [1, 2, 9], id="null-repeat-last"),
            pytest.param("v = 1, 2, 3\n v = 4, , 6", (1, 7), "v = 1, 7, 3\n v = 4, , 6", [4, 7, 6], id="kept"),
            pytest.param("v = 1, 2, 3\n v = 4, , 6", (0, 9), "v = 1, 2, 3\n v = 9, , 6", [9, 2, 6], id="later"),
            pytest.param("v(1) = 1\n v(2) = 2\n v(1) =", (0, 5), "v(1) = 5\n v(2) = 2\n v(1) =", [5, 2], id="indexed"),
            pytest.param("x = 1\n x =", (None, 2), "x = 2\n x =", 2, id="scalar"),
        ],
    )
    def test_an_edit_writes_to_the_entry_whose_value_it_reads(self, parser, body, edit, written, expected) -> None:
        """Test that the null is left as it is, and the file reads as the configuration."""
        config = parser.parse(f"&g\n {body}\n/\n")
        position, value = edit

        if position is None:
            config["g"]["x"] = value
        else:
            config["g"]["v"][position] = value

        assert str(config) == f"&g\n {written}\n/\n"
        assert list(config["g"].values()) == list(parser.parse(str(config))["g"].values()) == [expected]

    def test_a_whole_list_is_written_through_the_entries_it_reads(self, parser) -> None:
        """Test that each position is written where its value comes from."""
        config = parser.parse("&g\n v = 1, 2, 3\n v = 4, , 6\n/\n")

        config["g"]["v"] = [7, 8, 9]

        assert str(config) == "&g\n v = 1, 8, 3\n v = 7, , 9\n/\n"

    @pytest.mark.parametrize(
        ("key", "body"), [("x", "x = 1\n x ="), ("v", "v = 1, 2, 3\n v = 4, , 6"), ("v", "v = 1, 2, 3\n v = 2*")]
    )
    def test_deleting_the_key_deletes_the_null_too(self, parser, key, body) -> None:
        """Test that no line of the key is left to read the next time the file is."""
        config = parser.parse(f"&g\n {body}\n y = 1\n/\n")

        del config["g"][key]

        assert str(config) == "&g\n y = 1\n/\n"

    @pytest.mark.parametrize("body", ["v = 1, 2, 3\n v = 2*", "v = 1, 2, 3\n v = 4, , 6"])
    def test_the_list_cannot_change_its_length(self, parser, body) -> None:
        """Test the rule for a list written in several assignments, as the null makes it."""
        config = parser.parse(f"&g\n {body}\n/\n")

        with pytest.raises(ValueError, match="assigns it more than once"):
            config["g"]["v"].append(4)
        assert str(config) == f"&g\n {body}\n/\n"

    @pytest.mark.parametrize(
        ("type_changes", "error", "message"),
        [("refuse", TypeError, "change value type"), ("any", ValueError, "assigns it more than once")],
    )
    def test_the_value_cannot_change_its_type(self, type_changes: str, error: type, message: str) -> None:
        """Test that a scalar kept over a null takes no other type, under any policy."""
        config = FortranNMLParser(type_changes=type_changes).parse("&g\n x = 1\n x =\n/\n")

        with pytest.raises(error, match=message):
            config["g"]["x"] = "a"
        assert str(config) == "&g\n x = 1\n x =\n/\n"

    def test_renaming_renames_the_null_too(self, parser) -> None:
        """Test that a key kept over a null is renamed on each of its lines."""
        config = parser.parse("&g\n x = 1\n x =\n/\n")

        config["g"].rename("x", "y")

        assert str(config) == "&g\n y = 1\n y =\n/\n"
        assert dict(config["g"]) == {"Y": 1}

    @pytest.mark.parametrize("later", ["v = 3, 4, ,", "v = 3, 4, 5, ,"])
    def test_a_null_past_the_earlier_values_leaves_the_key_renamable(self, parser, later: str) -> None:
        """Test that an entry with nulls only past the earlier values reads on its own."""
        config = parser.parse(f"&g\n v = 1, 2\n {later}\n/\n")

        config["g"].rename("v", "w")

        assert str(config) == f"&g\n w = 1, 2\n {later.replace('v', 'w')}\n/\n"

    def test_a_list_gathered_from_the_entries_is_not_renamed(self, parser) -> None:
        """Test that a list whose values two entries write is refused, as an overlay is."""
        config = parser.parse("&g\n v = 1, 2, 3\n v = 4, , 6\n/\n")

        with pytest.raises(ValueError, match="not written under a key of its own"):
            config["g"].rename("v", "w")

    def test_a_valueless_key_alone_is_still_given_a_value_where_it_stands(self, parser) -> None:
        """Test that only a null with a value before it reads as that value."""
        config = parser.parse("&g\n x =\n y = 1\n/\n")

        config["g"]["x"] = 3

        assert str(config) == "&g\n x = 3\n y = 1\n/\n"


class TestRepeatCounts:
    """``repeat`` and ``REPEAT_COUNT``: ``n*v`` is *v* repeated *n* times."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("2*2.0", [2.0, 2.0]),
            ("3*", [None, None, None]),
            ("4*.true.", [True, True, True, True]),
            ("3*'ab'", ["ab", "ab", "ab"]),
            ("3*1, 2, 3", [1, 1, 1, 2, 3]),
            ("3*1, 2*2, 3", [1, 1, 1, 2, 2, 3]),
            ("1, 3*, 3, 4", [1, None, None, None, 3, 4]),
            ("2*(1.0, 2.0)", [1 + 2j, 1 + 2j]),
        ],
    )
    def test_a_repeat_expands_and_a_bare_count_is_null(self, parser, text, expected) -> None:
        """Test that "n*v" reads as v repeated n times, and a bare "n*" as n nulls.

        It is written where one value goes, so even "x = 3*1" is a list.
        """
        source = f"&L\nX = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["X"] == expected
        assert str(config) == source


class TestValueTypes:
    """The eight rules of ``?scalar``, one case each."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1", 1),
            ("-2", -2),
            ("1.5", 1.5),
            ("1e-10", 1e-10),
            ("1d-10", 1e-10),
            ("(3.0, 4.0)", 3 + 4j),
            ("(1d0, 2d0)", 1 + 2j),
            ("'text'", "text"),
            (".true.", True),
            ("continue", "continue"),
        ],
    )
    def test_each_value_type_reads_and_writes_back_unchanged(self, parser, text, expected) -> None:
        """Test integer, float, double, complex, double_complex, string, logical, bare word.

        ``double`` keeps Fortran's ``d`` exponent, which Python does not spell, as text.
        """
        source = f"&L\nA = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["A"] == expected
        assert str(config) == source

    @pytest.mark.parametrize("text", ["(1,2)", "(1.0, 2)", "(3.0, 4.0)", "(-1, +2)"])
    def test_either_component_of_a_complex_may_be_an_integer(self, parser, text) -> None:
        """Test that a complex is not required to write both components as floats."""
        source = f"&L\nA = {text}\n/\n"
        config = parser.parse(source)

        assert isinstance(config["L"]["A"], complex)
        assert str(config) == source

    @pytest.mark.parametrize(("text", "rule"), [("(1.0, 2.0)", "complex"), ("(1.0d0, 2.0)", "double_complex")])
    def test_a_complex_is_a_double_only_with_an_exponent_letter(self, parser, text, rule) -> None:
        """Test that ``(1.0, 2.0)`` is a ``complex`` node, though ``DCMPLX`` matches it too.

        Nothing read or written tells the two apart there; the tree is what would change.
        """
        tree = compile_grammar(parser.grammar, parser.algorithm).lark.parse(f"A = {text}\n", start="block")

        assert [node.data for node in tree.iter_subtrees() if "complex" in node.data] == [rule]

    @pytest.mark.parametrize(
        ("text", "expected"),
        [("inf", float("inf")), ("-inf", float("-inf")), ("Infinity", float("inf"))],
    )
    def test_an_infinity_is_a_float(self, parser, text, expected) -> None:
        """Test the ``IEEE`` terminal, read as a number rather than the word spelling it.

        Without it the bare-word rule claims them and ``x = inf`` is the string ``"inf"``.
        """
        source = f"&L\n  x = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["X"] == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [("1+0", 1.0), ("5-1", 0.5), ("1.5+2", 150.0), ("-2-1", -0.2)],
    )
    def test_the_exponent_letter_may_be_left_out(self, parser, text, expected) -> None:
        """Test ``BARE_EXPONENT``: a signed exponent needs no ``e`` before it.

        ``1+0`` is 1.0 (gfortran); the handler adds the ``e`` to convert, the text is kept.
        """
        source = f"&L\n  x = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["X"] == expected
        assert str(config) == source

    def test_a_not_a_number_is_a_float(self, parser) -> None:
        """Test NaN, which needs a test of its own: it does not compare equal to itself."""
        source = "&L\n  x = nan\n/\n"
        config = parser.parse(source)

        assert isinstance(config["L"]["X"], float)
        assert config["L"]["X"] != config["L"]["X"]
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("'plain'", "plain"),
            ("''", ""),
            ("'it''s'", "it's"),
            ('"a ""quoted"" word"', 'a "quoted" word'),
            ("'a!b'", "a!b"),
            ("'a/b'", "a/b"),
        ],
    )
    def test_a_quote_inside_a_string_is_written_twice(self, parser, text, expected) -> None:
        """Test Fortran's quoting rule, which is not the backslash escaping ``string`` uses.

        A "!" or a "/" inside a string is data, not a comment or a group terminator.
        """
        source = f"&L\nA = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["A"] == expected
        assert str(config) == source


class TestLogicals:
    """``FTRUE`` and ``FFALSE``: an optional dot, T or F, and an optional rest of word."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (".true.", True),
            (".TRUE.", True),
            (".false.", False),
            (".t.", True),
            (".f.", False),
            (".t", True),
            (".f", False),
            ("true", True),
            ("FALSE", False),
            ("T", True),
            ("f", False),
        ],
    )
    def test_every_spelling_reads_as_the_same_value(self, parser, text, expected) -> None:
        """Test the spellings Fortran accepts, all of which appear in real namelists.

        The WW3 namelists use a bare "T".
        """
        source = f"&L\nA = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["A"] is expected
        assert str(config) == source

    @pytest.mark.parametrize("name", ["f_icedir", "t_ref", "true_north", "false_x", "tx"])
    def test_a_logical_does_not_claim_the_start_of_a_key(self, parser, name) -> None:
        """Test the ``(?![A-Za-z0-9_])`` lookahead on both logical terminals.

        Without it, after a trailing comma, ``f_icedir`` reads as the value ``.false.`` and
        a key ``_icedir``: the file parses with a value invented and no error.
        """
        source = f"&L\nA = 'x',\n{name} = 1\n/\n"
        config = parser.parse(source)

        assert dict(config["L"]) == {"A": "x", name.upper(): 1}
        assert str(config) == source


class TestBareWords:
    """``BAREWORD``: an unquoted word as a string, tried last of all the value types."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("continue", "continue"),
            ("none", "none"),
            ("ocean_only", "ocean_only"),
            ("'quoted'", "quoted"),
            (".true.", True),
            ("T", True),
            ("12", 12),
        ],
    )
    def test_a_word_is_a_string_unless_another_type_claims_it(self, parser, text, expected) -> None:
        """Test the priorities: the logical spellings and numbers still win.

        CICE has "runtype=continue"; the CESM data models "import_data_fields = none".
        """
        source = f"&L\n  X = {text}\n/\n"
        config = parser.parse(source)

        assert config["L"]["X"] == expected
        assert str(config) == source

    @pytest.mark.parametrize("word", ["nan1", "true1", "f_icedir", "infinite", "t2m"])
    def test_a_word_opening_like_another_type_is_one_word(self, parser, word) -> None:
        """Test that a logical or an IEEE spelling ends where its word does, not before."""
        source = f"&L\n  X={word}\n/\n"
        config = parser.parse(source)

        assert config["L"]["X"] == word
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("z = 1", {"Z": 1}),
            ("t = 1", {"T": 1}),
            ("false = 1", {"FALSE": 1}),
            ("nan = 1", {"NAN": 1}),
            ("f(1) = 2", {"F": [2]}),
            ("inf (1) = 3", {"INF": [3]}),
            ("t%a = 1", {"T": {"A": 1}}),
        ],
    )
    def test_a_word_right_after_an_equals_may_be_the_next_key(self, parser, text, expected) -> None:
        """Test that a name being assigned is no value, whatever value it spells.

        With no blank between, the word is offered to the value terminals before ``key``.
        """
        source = f"&L\n  Y ={text}\n/\n"
        config = parser.parse(source)

        assert config["L"] == {"Y": None, **expected}
        assert str(config) == source

    def test_a_word_cannot_be_read_as_the_key_that_follows_it(self, parser) -> None:
        """Test the lookahead that stops a bare word being the key of the next assignment.

        After a continuation comma, "b" in "b = 1" would otherwise read as a value of "a".
        """
        source = "&L\n  a = 'x',\n  b = 1\n/\n"
        config = parser.parse(source)

        assert dict(config["L"]) == {"A": "x", "B": 1}
        assert str(config) == source


class TestCommentsAndBlankLines:
    """``fortran_comment``, ``empty_line`` and the ``line_end`` that carries them."""

    @pytest.mark.parametrize(
        "source",
        [
            "&L ! after the group name\n  A = 1\n/\n",
            "&L\n  A = 1  ! after an assignment\n/\n",
            "&L\n  ! on a line of its own\n  A = 1\n/\n",
            "&L\n\n  A = 1\n\n/\n",
            "&L\n  A = 1,  ! inside a list\n      2\n/\n",
        ],
    )
    def test_a_comment_or_a_blank_line_survives_untouched(self, parser, source) -> None:
        """Test every position a comment may take, and the blank line that carries none.

        A blank line and a comment-only line are one rule, told apart by a comment node.
        """
        assert str(parser.parse(source)) == source


class TestFreeTextBetweenGroups:
    """``random_text`` and ``ANYTHING``: text a namelist file may carry around groups."""

    @pytest.mark.parametrize(
        "source",
        [
            "header\n&L\nA=1\n/\n",
            "&L\nA=1\n/\ntrailer\n",
            "\n&A\n  x = 1\n/\n\n! a comment\n some free text \n\n&B\n  y = 2\n/\n",
        ],
    )
    def test_text_before_between_and_after_groups_is_kept(self, parser, source) -> None:
        """Test that free text round-trips and does not become part of any group."""
        config = parser.parse(source)

        assert all(isinstance(value, dict) for value in config.values())
        assert str(config) == source

    def test_a_line_starting_with_an_ampersand_is_never_free_text(self, parser) -> None:
        """Test that a line opening a group is never free text.

        Else a group the grammar cannot derive was read as text and silently dropped.
        """
        with pytest.raises(UnexpectedInput):
            parser.parse("&A\n  x = 1\n&B\n  y = 2\n/\n")

    def test_a_dollar_group_is_not_free_text_either(self, parser) -> None:
        """Test the second lookahead, which closes the same hole for the older delimiter.

        A file like this used to lose ``MYGRP`` and still round-trip byte for byte.
        """
        source = "$mygrp\n  x = 1\n$end\n&other\n  y = 2\n/\n"
        config = parser.parse(source)

        assert list(config) == ["MYGRP", "OTHER"]
        assert str(config) == source

    @pytest.mark.parametrize(
        "source",
        [
            "",
            "\n",
            "   \n",
            "! a comment\n",
            "! one\n\n! two",
            "\ufeff! a byte-order mark\n",
            "%TEST\na=1\n%TEST",
            "TEST%\na=1\nTEST%",
            "BLOCK\n TEST ='a'/",
        ],
    )
    def test_a_file_with_no_group_is_an_empty_configuration(self, parser, source) -> None:
        """Test that text with no group in it is all free text, as f90nml reads it.

        A file whose every group was deleted is one, and it could not be read back.
        """
        config = parser.parse(source)

        assert config == {}
        assert str(config) == source

    @pytest.mark.parametrize("comment", ["$ ---- a comment ----", "$", "$   spaced"])
    def test_a_bare_dollar_still_starts_free_text(self, parser, comment) -> None:
        """Test that the lookahead needs a name after the ``$`` before it stops being text.

        WW3 writes comments this way (884 lines in the namelists on hand).
        """
        source = f"{comment}\n&g\n  x = 1\n/\n"
        config = parser.parse(source)

        assert list(config) == ["G"]
        assert str(config) == source


class TestRejected:
    """Input this dialect refuses, rather than reading as something else."""

    @pytest.mark.parametrize(
        "source",
        [
            "&LIST\nTEST : 'a'\n/",
            "&LIST\nTEST = @maybe\n/",
            "&LIST\nTEST = 'unterminated\n/",
            "&TEST\na=1 \n2\n/",
            "&BLOCK\n VAR1=1\n&e",
            "&L\n  nonsense @@@\n/\n",
            "\ufeff&ocean_nml\n  dt = 1800.0\n/\n",
            "\ufeff&a\n x = 1\n/\n&b\n y = 2\n/\n",
            "\ufeff$g\n x = 1\n/\n",
            "&a\n x = 1\n/\n\f&b\n y = 2\n/\n",
            # An assignment running on from a value, which gfortran ignores or refuses.
            "&g\n a = 3b = 2\n/\n",
            "&g\n a = 1.b = 2\n/\n",
            "&g\n a = 'x'b = 2\n/\n",
            '&g\n a = "x"b = 2\n/\n',
            "&g\n t%c = 3k = 3*0\n/\n",
        ],
    )
    def test_malformed_input_raises(self, parser, source) -> None:
        """Test that each of these raises rather than parsing.

        Which ``UnexpectedInput`` Lark raises is not a promise the parser makes.
        """
        with pytest.raises(UnexpectedInput):
            parser.parse(source)


# =============================================================================
# The round trip
# =============================================================================


class TestRoundTripFidelity:
    """Reading a file and writing it back out unchanged, byte for byte."""

    @pytest.mark.parametrize(
        ("name", "source"),
        [
            ("crlf line endings", "&L\r\nA = 1\r\n/\r\n"),
            ("no trailing newline", "&L\nA = 1\n/"),
            ("tab indentation", "&L\n\tA\t=\t1\n/\n"),
            ("no leading newline", "&L\nA = 1\n/\n"),
            ("empty group", "&L\n/\n"),
        ],
    )
    def test_the_shape_of_the_file_survives(self, parser, name, source) -> None:
        """Test the line and whitespace forms the terminals admit.

        CRLF files keep their carriage returns, and a missing final newline stays missing.
        """
        assert str(parser.parse(source)) == source

    def test_a_key_may_hold_digits_and_underscores(self, parser) -> None:
        """Test that a key is a name as ``CNAME`` has it, and keeps its case in the file."""
        source = "&L\nA_1b = 1\n/\n"
        config = parser.parse(source)

        assert dict(config["L"]) == {"A_1B": 1}
        assert str(config) == source


class TestAssignmentSpacing:
    """The ``eq`` rule: whitespace is written back on the side of "=" it came from."""

    @pytest.mark.parametrize(
        "source",
        [
            "&L\nA = 1\n/\n",
            "&L\nA= 1\n/\n",
            "&L\nA =1\n/\n",
            "&L\nA=1\n/\n",
            "&L\nA  =  1\n/\n",
            "&L\nA=  0 , 1 ,\n/\n",
        ],
    )
    def test_whitespace_stays_on_its_own_side(self, parser, source) -> None:
        """Test that the position of a single whitespace run survives.

        The ``eq`` rule binds the leading whitespace to "=", else "A= 1" comes back "A =1".
        """
        assert str(parser.parse(source)) == source


class TestEditingAValue:
    """Writing a value back into the file, changing that and nothing else."""

    def test_a_scalar_rewrites_only_its_own_token(self, parser) -> None:
        """Test that the rest of the line, including a comment, is left alone."""
        config = parser.parse("&L\n  X = 1  ! note\n  Y = 2\n/\n")

        config["L"]["X"] = 7

        assert str(config) == "&L\n  X = 7  ! note\n  Y = 2\n/\n"

    @pytest.mark.parametrize(
        ("written", "value", "rewritten"),
        [
            (".true.", False, ".false."),
            (".TRUE.", False, ".FALSE."),
            ("T", False, "F"),
            ("true", False, "false"),
            ("TRUE", False, "FALSE"),
            (".t.", False, ".f."),
            (".t", False, ".f"),
            ("f", True, "t"),
        ],
    )
    def test_a_logical_keeps_its_dots_case_and_length(self, parser, written, value, rewritten) -> None:
        """Test that a file written with bare logicals does not acquire dotted ones."""
        config = parser.parse(f"&L\n  b = {written}\n/\n")

        config["L"]["B"] = value

        assert str(config) == f"&L\n  b = {rewritten}\n/\n"
        assert parser.parse(str(config))["L"]["B"] is value

    def test_a_string_holding_both_quote_characters(self, parser) -> None:
        """Test that doubling the quote puts every string within reach.

        A format that wraps a value verbatim has to refuse such a string.
        """
        config = parser.parse("&L\nA = 'x'\n/\n")

        config["L"]["A"] = """he said "no" and it's fine"""

        assert str(config) == "&L\nA = 'he said \"no\" and it''s fine'\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize("value", ["true", "t", "F", "false", "café"])
    def test_a_bare_word_refuses_a_value_that_would_change_type(self, parser, value) -> None:
        """Test that ``true`` written into an unquoted value is a logical, not a string.

        Nothing delimits an unquoted value, so what would change its type is refused.
        """
        config = parser.parse("&L\n  w = continue\n/\n")

        with pytest.raises(TypeError):
            config["L"]["W"] = value

        assert str(config) == "&L\n  w = continue\n/\n"

    @pytest.mark.parametrize(
        ("text", "value", "error"),
        [
            ("x = 1, 2", [5, "text"], TypeError),
            ("x = 1.0, 2.0", [5.0, float("nan")], UnsupportedEntryError),
            ("x = 1, 3*2", [5, "t", "t", "t"], TypeError),
            ("x = 1, 3*2", [5, 2, 2, 7], ValueError),
        ],
    )
    def test_a_list_the_file_cannot_take_leaves_the_file_and_the_list_as_they_were(
        self, parser, text, value, error
    ) -> None:
        """Test that a refused list is refused as a whole.

        No element ahead of the refused one may be written, or file and dict disagree.
        """
        config = parser.parse(f"&L\n  {text}\n/\n")
        before = list(config["L"]["X"])

        with pytest.raises(error):
            config["L"]["X"] = value

        assert str(config) == f"&L\n  {text}\n/\n"
        assert config["L"]["X"] == before

    def test_file_order_has_each_occurrence_of_a_group_written_twice(self, parser) -> None:
        """Test a group held as a ``ConfigBlockList``, each occurrence in its place."""
        config = parser.parse("&a\n  x = 1\n/\n&b\n  y = 2\n/\n&a\n  x = 3\n/\n")

        assert config.file_order() == [("A", 0), ("B", None), ("A", 1)]
        assert config["A"][0]["X"] == 1

    def test_a_finite_value_over_a_nan_or_an_infinity(self, parser) -> None:
        """Test a real written over ``nan``, which holds no notation to keep."""
        config = parser.parse("&L\n  x = nan\n  y = 1.0, Infinity, 2.0\n/\n")

        config["L"]["X"] = 1.5
        config["L"]["Y"][1] = 3.0

        assert str(config) == "&L\n  x = 1.5\n  y = 1.0, 3.0, 2.0\n/\n"

    def test_one_list_element_leaves_the_others_as_written(self, parser) -> None:
        """Test that writing one element does not rewrite the notation of the rest."""
        config = parser.parse("&L\n  x = 1.0d0, 2.0D0, 1.5e3, 1e-5\n/\n")

        config["L"]["X"][1] = 3.0

        assert str(config) == "&L\n  x = 1.0d0, 3.0D0, 1.5e3, 1e-5\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_nan_in_a_list_does_not_block_writing_the_rest(self, parser) -> None:
        """Test that an element which cannot be written anew is left alone."""
        config = parser.parse("&L\n  x = 1.0, nan, 2.0\n/\n")

        config["L"]["X"][0] = 5.0

        assert str(config) == "&L\n  x = 5.0, nan, 2.0\n/\n"

    def test_one_element_of_a_repeat_is_not_written_on_its_own(self, parser) -> None:
        """Test that a run is not split: "6*9.0" is six values written once.

        The caller is told to delete the key and assign it again.
        """
        config = parser.parse("&L\n  X = 6*9.0, 4.0   ! keep me\n/\n")

        with pytest.raises(ValueError, match="delete it and assign it again"):
            config["L"]["X"][2] = 8.0

        assert str(config) == "&L\n  X = 6*9.0, 4.0   ! keep me\n/\n"
        assert config["L"]["X"] == [9.0] * 6 + [4.0]

    def test_a_repeat_given_one_new_value_is_rewritten_in_place(self, parser) -> None:
        """Test that setting a run alike keeps its count and the comment."""
        config = parser.parse("&L\n  X = 6*9.0, 4.0   ! keep me\n/\n")

        config["L"]["X"] = [9.5] * 6 + [4.0]

        assert str(config) == "&L\n  X = 6*9.5, 4.0   ! keep me\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_rewriting_a_repeat_leaves_the_rest_of_the_entry_alone(self, parser) -> None:
        """Test that a comment or a line break between the entry's other values survives."""
        config = parser.parse("&L\n  x = 2*9.0, ! keep me\n      1.0\n/\n")

        config["L"]["X"] = [8.0, 8.0, 1.0]

        assert str(config) == "&L\n  x = 2*8.0, ! keep me\n      1.0\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(("values", "written"), [([5, 5, 5], "3*5"), ([1, 1, 1], "3*1")])
    def test_a_whole_list_of_one_value_may_replace_a_repeat(self, parser, values, written) -> None:
        """Test that a list all alike is written back as the run it replaces."""
        config = parser.parse("&L\n  X = 3*1\n/\n")

        config["L"]["X"] = values

        assert str(config) == f"&L\n  X = {written}\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize("values", [[1, 2, 3], [1, 1, 2]])
    def test_a_list_that_is_not_all_alike_cannot_replace_a_repeat(self, parser, values) -> None:
        """Test that a run cannot be split in place, however the whole list is given."""
        config = parser.parse("&L\n  X = 3*1\n/\n")

        with pytest.raises(ValueError, match="delete it and assign it again"):
            config["L"]["X"] = values

        assert str(config) == "&L\n  X = 3*1\n/\n"

    def test_a_repeat_is_as_strict_about_types_as_any_value(self, parser) -> None:
        """Test that a repeat of nulls names no type, so there is no notation to write."""
        nulls = parser.parse("&L\n  X = 3*\n/\n")
        with pytest.raises(TypeError):
            nulls["L"]["X"][0] = 1

        integers = parser.parse("&L\n  X = 3*1\n/\n")
        with pytest.raises(TypeError):
            integers["L"]["X"] = ["a", "a", "a"]

        assert str(integers) == "&L\n  X = 3*1\n/\n"

    def test_a_null_repeat_does_not_block_the_real_values(self, parser) -> None:
        """Test that only the run of nulls is unwritable, not the whole list."""
        config = parser.parse("&L\n  x = 2*, 1\n/\n")
        assert config["L"]["X"] == [None, None, 1]

        config["L"]["X"][2] = 5
        assert str(config) == "&L\n  x = 2*, 5\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

        # Writing *into* a null is still refused: there is no value there to change.
        with pytest.raises(TypeError):
            config["L"]["X"][0] = 5

    def test_a_slice_may_be_assigned_from_a_one_shot_iterable(self, parser) -> None:
        """Test that the values are not taken twice.

        A second read of the iterable got nothing, leaving the list shorter than its nodes.
        """
        config = parser.parse("&L\n  x = 1.0, 2.0, 3.0, 4.0\n/\n")
        values = config["L"]["X"]

        values[1:3] = (value for value in [8.0, 9.0])

        assert list(values) == [1.0, 8.0, 9.0, 4.0]
        assert str(config) == "&L\n  x = 1.0, 8.0, 9.0, 4.0\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_an_array_spread_over_lines_is_edited_as_one_key(self, parser) -> None:
        """Test that each element is still backed by the node that wrote it."""
        source = "&L\n  latpnt(1)=90.0,\n  latpnt(2)=-65.0,\n  z = 5\n/\n"
        config = parser.parse(source)

        assert config["L"]["LATPNT"] == [90.0, -65.0]

        config["L"]["LATPNT"][1] = -60.0
        assert str(config) == source.replace("-65.0", "-60.0")
        assert dict(parser.parse(str(config))) == dict(config)

    def test_an_entry_with_a_blank_before_its_qualifier(self, parser) -> None:
        """Test that the value of ``x (1) = 0.1`` is rewritten and the blank stays."""
        config = parser.parse("&grp\n x (1) = 0.1\n/\n")

        config["GRP"]["X"][0] = 0.5

        assert str(config) == "&grp\n x (1) = 0.5\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_list_continued_by_lines_opening_with_a_comma(self, parser) -> None:
        """Test one element, then a whole repeat, of a list carried on by leading commas."""
        config = parser.parse("&grp\n x = 1.0\n ,   3.0    , 4*1.0\n/\n")

        config["GRP"]["X"][1] = 2.5
        config["GRP"]["X"][2:] = [9.0] * 4

        assert str(config) == "&grp\n x = 1.0\n ,   2.5    , 4*9.0\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_position_the_file_never_wrote_cannot_be_assigned(self, parser) -> None:
        """Test that a gap stays a gap: there is no text behind it to change."""
        config = parser.parse("&L\n  v(1) = 1\n  v(4) = 4\n/\n")

        with pytest.raises(ValueError):
            config["L"]["V"][1] = 9

        assert str(config) == "&L\n  v(1) = 1\n  v(4) = 4\n/\n"

    def test_a_whole_array_may_be_replaced_over_a_gap(self, parser) -> None:
        """Test that the replacement has to leave an unwritten position null."""
        config = parser.parse("&L\n  v(1) = 1\n  v(4) = 4\n/\n")

        config["L"]["V"] = [7, None, None, 9]

        assert str(config) == "&L\n  v(1) = 7\n  v(4) = 9\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

        with pytest.raises(ValueError):
            config["L"]["V"] = [7, 8, None, 9]

    def test_entries_whose_positions_interleave(self, parser) -> None:
        """Test writing an array whose entries alternate with each other.

        ``v(1:3:2)`` and ``v(2)`` interleave, and a repeat is written as a whole.
        """
        config = parser.parse("&L\n  v(1:3:2) = 2*1\n  v(2) = 7\n/\n")
        assert config["L"]["V"] == [1, 7, 1]

        config["L"]["V"] = [9, 8, 9]

        assert str(config) == "&L\n  v(1:3:2) = 2*9\n  v(2) = 8\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

        with pytest.raises(ValueError, match="delete it and assign it again"):
            config["L"]["V"] = [9, 8, 7]

    def test_entries_whose_positions_overlap_are_written_through_what_survives(self, parser) -> None:
        """Test an entry partly overridden by a later one, whose rest the list holds.

        Only the nodes the list reads from are written; the overridden position stays.
        """
        config = parser.parse("&L\n  a = 1, 3*7\n  a(1) = 0\n/\n")
        assert config["L"]["A"] == [0, 7, 7, 7]

        config["L"]["A"] = [5, 7, 7, 7]

        assert str(config) == "&L\n  a = 1, 3*7\n  a(1) = 5\n/\n"

    def test_a_merged_derived_type_is_editable_in_place(self, parser) -> None:
        """Test that writing through a merged block reaches the line that holds the value.

        The merged node is not in the tree, but its children are the real ones.
        """
        text = "&L\n  filename%met = 'x.nc'   ! met file\n  z = 1\n  filename%out = 'y.nc'\n/\n"
        config = parser.parse(text)

        config["L"]["FILENAME"]["OUT"] = "z.nc"

        assert str(config) == text.replace("'y.nc'", "'z.nc'")
        assert dict(parser.parse(str(config))) == dict(config)


class TestAddingAnEntry:
    """Writing a key the file does not have, in the format's own syntax."""

    def test_the_values_a_namelist_can_write(self, parser) -> None:
        """Test the notation chosen for each type of new value."""
        config = parser.parse("&L\n  X = 1\n/\n")

        config["L"]["B"] = True
        config["L"]["S"] = "text"
        config["L"]["N"] = None

        # Fortran logicals, and a quoted string since a new value is never written bare.
        assert str(config) == '&L\n  X = 1\n  B = .true.\n  S = "text"\n  N =\n/\n'
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("donor", "added"),
        [("  x =1", "  N =5"), ("  x= 1", "  N= 5"), ("  x = 1", "  N = 5"), ("  x=1", "  N=5")],
    )
    def test_the_spacing_of_a_neighbour_is_copied_to_the_right_side(self, parser, donor, added) -> None:
        """Test that a new entry puts the whitespace where its neighbour put it.

        A single run is ambiguous: ``x =1`` and ``x= 1`` each have one.
        """
        config = parser.parse(f"&L\n{donor}\n/\n")

        config["L"]["N"] = 5

        assert str(config) == f"&L\n{donor}\n{added}\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("source", "key", "value", "expected"),
        [
            pytest.param("&L\n  S = 'abc'\n/\n", "T", "x", "&L\n  S = 'abc'\n  T = 'x'\n/\n", id="quote"),
            pytest.param(
                "&L\n  S = 'a', 'b'\n/\n",
                "T",
                ["x", "y", "z"],
                "&L\n  S = 'a', 'b'\n  T = 'x', 'y', 'z'\n/\n",
                id="list-quote",
            ),
            pytest.param("&L\n  F = T\n/\n", "G", False, "&L\n  F = T\n  G = F\n/\n", id="bare-logical"),
            pytest.param(
                "&L\n  F = .TRUE.\n/\n", "G", False, "&L\n  F = .TRUE.\n  G = .FALSE.\n/\n", id="dotted-logical"
            ),
            pytest.param(
                "&L\r\n  X = 1 ! one\r\n/\r\n", "Y", 2, "&L\r\n  X = 1 ! one\r\n  Y = 2\r\n/\r\n", id="windows-line-end"
            ),
            pytest.param("&L X = 1 /\n", "Y", 2, "&L X = 1 Y = 2 /\n", id="one-line-group"),
            pytest.param("&L\n  X (1) = 1\n/\n", "Y", 2, "&L\n  X (1) = 1\n  Y = 2\n/\n", id="blank-qualifier"),
        ],
    )
    def test_a_new_entry_is_written_like_its_neighbour(self, parser, source, key, value, expected) -> None:
        """Test that the nearest entry of the same kind is copied, notation and all.

        Quotes, logical spelling, line ending, and a one-line group staying on one line.
        """
        config = parser.parse(source)

        config["L"][key] = value

        assert str(config) == expected
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            pytest.param("&L\nN=1\nS='x'/\n", "&L\nN=1\nS='x' Y=2/\n", id="after-a-quote"),
            pytest.param("&L\nR=1./\n", "&L\nR=1. Y=2/\n", id="after-a-point"),
            pytest.param("&L\nF=.true./\n", "&L\nF=.true. Y=2/\n", id="after-a-logical"),
            pytest.param("&L\nS='x'&end\n", "&L\nS='x' Y=2&end\n", id="before-an-ampersand-end"),
            pytest.param("$L\nS='x'$end\n", "$L\nS='x' Y=2$end\n", id="before-a-dollar-end"),
        ],
    )
    def test_a_new_key_on_the_line_of_the_last_value_is_written_apart_from_it(self, parser, source, expected) -> None:
        """Test that a key added to a group closing on its last value's line can be read.

        The copy of the last entry has no blank before it, and ``Y`` there would be refused.
        """
        config = parser.parse(source)

        config["L"]["Y"] = 2

        assert str(config) == expected
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("key", "value", "added"),
        [("NEW", 5, "  NEW      = 5\n"), ("L", [1, 2], "  L = 1, 2\n"), ("S", "x", '  S      = "x"\n')],
    )
    def test_a_new_key_after_a_line_a_comma_opens_is_indented_like_that_line(self, parser, key, value, added) -> None:
        """Test that the blanks before CICE's comma are the indent, not the one after it.

        The comma ends the line above, so the entry it opens starts with a single blank.
        """
        source = "&setup_nml\n    days_per_year  = 365\n  , year_init      = 0001\n/\n"
        config = parser.parse(source)

        config["SETUP_NML"][key] = value

        assert str(config) == source.replace("/\n", added + "/\n")
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_after_a_comma_left_by_a_deletion_is_spaced_after_it(self, parser) -> None:
        """Test that a comma the deleted last line of a CICE group leaves is followed."""
        config = parser.parse("&setup_nml\n    days_per_year  = 365\n  , year_init      = 0001\n  , istep0 = 0\n/\n")

        del config["SETUP_NML"]["ISTEP0"]
        config["SETUP_NML"]["NEW"] = 5

        assert str(config) == "&setup_nml\n    days_per_year  = 365\n  , year_init      = 0001\n  , NEW      = 5\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_in_a_group_a_comma_opens_is_indented_like_its_last_line(self, parser) -> None:
        """Test that the comma before the first assignment changes nothing below it."""
        config = parser.parse(FIRST_COMMA_GROUP)

        config["SETUP_NML"]["NEW"] = 5

        assert str(config) == FIRST_COMMA_GROUP.replace("/\n", "  NEW = 5\n/\n")

    def test_a_new_key_below_the_one_line_a_comma_opens_is_indented_like_the_comma(self, parser) -> None:
        """Test a group of one assignment, whose comma is the group's, not a line's."""
        config = parser.parse("&g\n    , a = 1\n/\n")

        config["G"]["B"] = 2

        assert str(config) == "&g\n    , a = 1\n    B = 2\n/\n"

    def test_a_new_key_below_the_first_in_an_emptied_group_is_indented_like_the_comma(self, parser) -> None:
        """Test a group a comma opens whose assignments were all deleted, then refilled.

        The first new assignment follows the comma as the template writes it.
        """
        config = parser.parse(FIRST_COMMA_GROUP)
        config["SETUP_NML"].clear()

        config["SETUP_NML"].update({"A": 1, "B": [1, 2]})

        assert str(config) == "&setup_nml\n  ,A = 1\n  B = 1, 2\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize("value", [{"A": 1}, {"A": [1, 2]}, {"A": 1, "B": 2}])
    def test_a_new_group_after_one_a_comma_opens_copies_the_comma(self, parser, value) -> None:
        """Test that the comma is copied with the group, and the new group reads back.

        How the first assignment is spaced after it is left open: the lines a comma opens
        are indented like it, and the first takes that indent too, where one blank would
        match the group copied.
        """
        config = parser.parse(FIRST_COMMA_GROUP)

        config["NEW"] = value

        assert str(config).startswith(FIRST_COMMA_GROUP + "&NEW\n  ,")
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_group_after_a_group_whose_lines_a_comma_opens(self, parser) -> None:
        """Test that the new group's contents are indented like the lines of the last."""
        config = parser.parse("&setup_nml\n    days_per_year  = 365\n  , year_init      = 0001\n/\n")

        config["NEW"] = {"A": 1}

        assert str(config).endswith("/\n&NEW\n  A      = 1\n/\n")
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_group_copies_the_delimiters_of_the_last(self, parser) -> None:
        """Test that a file written with ``$`` and ``$end`` gets a new group written so."""
        config = parser.parse("$L\n  X = 1\n$end\n")

        config["NEW"] = {"A": 1}

        assert str(config) == "$L\n  X = 1\n$end\n$NEW\n  A = 1\n$end\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_lands_after_a_comment_run(self, parser) -> None:
        """Test that a comment continuing below an assignment is not written into.

        One past the entry is the second line of a comment begun on the entry's own line.
        """
        config = parser.parse("&L\n  X = 1  ! what X is\n  ! ...continued\n/\n")

        config["L"]["NEW"] = 2

        assert str(config) == "&L\n  X = 1  ! what X is\n  ! ...continued\n  NEW = 2\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_is_written_as_given_and_stored_upper_cased(self, parser) -> None:
        """Test that a key matches case-insensitively however the file spelled it."""
        config = parser.parse("&L\n  Var = 4\n/\n")

        config["L"]["newvar"] = 1

        assert "NEWVAR" in dict(config["L"])
        assert config["L"]["NewVar"] == 1
        assert str(config) == "&L\n  Var = 4\n  newvar = 1\n/\n"

        # Assigning again finds the existing key rather than adding a second entry.
        config["L"]["NEWVAR"] = 2
        assert str(config) == "&L\n  Var = 4\n  newvar = 2\n/\n"

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("&L\n  X = 1\n/\n", "&L\n  X = 1\n/\n&NEW\n  A = 1\n/\n"),
            ("&L\nX = 1\n/\n", "&L\nX = 1\n/\n&NEW\nA = 1\n/\n"),
        ],
    )
    def test_a_new_group_indents_its_contents_like_the_groups_already_there(self, parser, source, expected) -> None:
        """Test that a group created by an assignment copies its neighbour's indentation.

        Created empty, it has no entry to copy; an unindented file gets an unindented group.
        """
        config = parser.parse(source)

        config["NEW"] = {"A": 1}

        assert str(config) == expected
        assert dict(parser.parse(str(config))) == dict(config)

    def test_the_style_of_a_new_group_reaches_keys_added_later(self, parser) -> None:
        """Test that a block keeps the style until it has an entry of its own to copy."""
        config = parser.parse("&L\n  X = 1\n/\n")

        config["NEW"] = {}
        config["NEW"]["A"] = 1

        assert str(config) == "&L\n  X = 1\n/\n&NEW\n  A = 1\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_group_goes_above_a_trailing_comment(self, parser) -> None:
        """Test the known limitation of free text between groups.

        Between groups the grammar lumps every line into one ``random_text`` blob.
        """
        config = parser.parse("&L\n  X = 1\n/\n! a top-level comment\n")

        config["NEW"] = {"A": 1}

        assert str(config) == "&L\n  X = 1\n/\n&NEW\n  A = 1\n/\n! a top-level comment\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("source", "written"),
        [
            pytest.param("", "&NEW\nA = 1\n/\n", id="an-empty-file"),
            pytest.param("! a comment\n", "&NEW\nA = 1\n/\n! a comment\n", id="comments-only"),
        ],
    )
    def test_a_group_goes_into_a_file_with_none(self, parser, source, written) -> None:
        """Test that a file with no group takes one, above its free text.

        Free text after a last group goes below a new group too.
        """
        config = parser.parse(source)

        config["NEW"] = {"A": 1}

        assert str(config) == written
        assert dict(parser.parse(written)) == dict(config)

    def test_what_a_namelist_cannot_express(self, parser) -> None:
        """Test the additions the format has no syntax for."""
        config = parser.parse("&L\n  X = 1\n/\n")

        # Assignments exist only inside a namelist group.
        with pytest.raises(TypeError):
            config["TOPLEVEL"] = 1

        # Namelists do not nest, and a derived type is written by its components, so one
        # with none has nothing to write.
        with pytest.raises(TypeError):
            config["L"]["NESTED"] = {}

        # The grammar has no value type for a path.
        with pytest.raises(TypeError):
            config["L"]["P"] = Path("/x/y")

        assert str(config) == "&L\n  X = 1\n/\n"


class TestAddingADerivedTypeComponent:
    """A key added to a derived type, which is written one component per line.

    No body of its own: the line goes in the group, after the last line of the type.
    """

    @pytest.mark.parametrize(
        ("source", "path", "key", "expected"),
        [
            pytest.param(
                "&L\n A%B = 1\n A%C = 2\n/\n", ["L", "A"], "d", "&L\n A%B = 1\n A%C = 2\n A%d = 3\n/\n", id="merged"
            ),
            pytest.param("&L\n A%B = 1\n/\n", ["L", "A"], "C", "&L\n A%B = 1\n A%C = 3\n/\n", id="single"),
            pytest.param(
                "&l\n  a%b = 1\n  x = 2\n/\n", ["l", "a"], "c", "&l\n  a%b = 1\n  a%c = 3\n  x = 2\n/\n", id="mid-group"
            ),
            pytest.param(
                "&l\n  a%b%c = 1\n  x = 2\n/\n",
                ["l", "a", "b"],
                "d",
                "&l\n  a%b%c = 1\n  a%b%d = 3\n  x = 2\n/\n",
                id="nested",
            ),
            pytest.param(
                "&l\n  a%b%c = 1\n  x = 2\n/\n",
                ["l", "a"],
                "e",
                "&l\n  a%b%c = 1\n  a%e = 3\n  x = 2\n/\n",
                id="outer-level",
            ),
        ],
    )
    def test_goes_after_the_last_line_of_the_type(self, parser, source, path, key, expected) -> None:
        """Test that the type keeps its lines together, spelled as the file spells it."""
        config = parser.parse(source)
        held = config
        for step in path:
            held = held[step]

        held[key] = 3

        assert str(config) == expected
        assert dict(parser.parse(str(config))) == dict(config)
        # A reference held to the type sees the new component.
        assert held[key] == 3

    def test_a_new_type_is_written_by_its_components(self, parser) -> None:
        """Test that a dict for a type the group does not have is a line per component."""
        config = parser.parse("&L\n  X = 1\n/\n")

        config["L"]["NESTED"] = {"A": 1, "B": {"C": 2, "D": 3}, "E": 4}

        assert str(config) == ("&L\n  X = 1\n  NESTED%A = 1\n  NESTED%B%C = 2\n  NESTED%B%D = 3\n  NESTED%E = 4\n/\n")
        assert dict(parser.parse(str(config))) == dict(config)
        assert config["L"]["NESTED"] == {"A": 1, "B": {"C": 2, "D": 3}, "E": 4}

    def test_the_group_around_a_type_still_takes_keys_of_its_own(self, parser) -> None:
        """Test that a key of the group goes after the last entry, as ever."""
        config = parser.parse("&L\n A%B = 1\n/\n")

        config["L"]["NEW"] = 2

        assert str(config) == "&L\n A%B = 1\n NEW = 2\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)


class TestChangingTheTypeOfAValue:
    """A value of another type, written where the old one was by a parser taking it."""

    @pytest.mark.parametrize(
        ("before", "value", "after"),
        [
            ("fields_in = 'single'   ! the input field", ["a,b", "c"], "fields_in = 'a,b', 'c'   ! the input field"),
            ("fields_in = 'a', 'b'   ! the input field", "001", "fields_in = '001'   ! the input field"),
            ("x = 1.0D-06", [2e-6, 3e-6], "x = 2.0D-06, 3.0D-06"),
        ],
        ids=["scalar-to-list", "list-to-scalar", "notation-kept"],
    )
    def test_the_entry_keeps_its_place_its_comment_and_its_notation(self, before, value, after) -> None:
        """Test a character variable switched between a scalar and a list.

        The experiment generator does this, and deleted and added the entry again to do it.
        """
        typed = FortranNMLParser(type_changes="shape")
        config = typed.parse(f"&grp\n  {before}\n  other = 1\n/\n")
        key = before.split("=")[0].strip()

        config["grp"][key] = value

        assert str(config) == f"&grp\n  {after}\n  other = 1\n/\n"
        assert typed.parse(str(config))["grp"][key] == value

    def test_another_entry_on_the_line_stays(self) -> None:
        config = FortranNMLParser(type_changes="any").parse("&grp\n  x = 1, y = 2  ! two\n/\n")

        config["grp"]["x"] = ["p", "q"]

        assert str(config) == '&grp\n  x = "p", "q", y = 2  ! two\n/\n'

    @pytest.mark.parametrize(
        ("text", "reason"),
        [("v(3:4) = 1.0, 2.0", "array qualifiers"), ("v = 3*1.0", "repeat count")],
        ids=["qualified", "repeated"],
    )
    def test_values_the_new_text_would_lose(self, text, reason) -> None:
        """Test that what says more than the values do is refused rather than dropped."""
        config = FortranNMLParser(type_changes="any").parse(f"&grp\n  {text}\n/\n")

        with pytest.raises(ValueError, match=f"Cannot change the type of 'V': .*{reason}"):
            config["grp"]["v"] = "x"

        assert str(config) == f"&grp\n  {text}\n/\n"


class TestResizingAList:
    """A list that grows or shrinks, laid out around the elements that stay."""

    MIXED = "&L\n  x = 1, 2,  ! c\n     3, 4\n/\n"
    ONE_PER_LINE = "&L\n  x = 1,\n      2,\n      3\n/\n"
    LEADING_COMMAS = "&L\n x = 1.0\n ,   3.0    , 2.0\n , 4.0\n/\n"

    @pytest.mark.parametrize(
        ("source", "change", "written"),
        [
            pytest.param(MIXED, lambda x: x.insert(2, 9), "&L\n  x = 1, 2, 9,  ! c\n     3, 4\n/\n", id="mixed-insert"),
            pytest.param(MIXED, lambda x: x.remove(2), "&L\n  x = 1,  ! c\n     3, 4\n/\n", id="mixed-delete-before"),
            pytest.param(MIXED, lambda x: x.remove(3), "&L\n  x = 1, 2,  ! c\n     4\n/\n", id="mixed-delete-after"),
            pytest.param(
                ONE_PER_LINE,
                lambda x: x.append(4),
                "&L\n  x = 1,\n      2,\n      3,\n      4\n/\n",
                id="one-per-line-append",
            ),
            pytest.param(ONE_PER_LINE, lambda x: x.pop(), "&L\n  x = 1,\n      2\n/\n", id="one-per-line-pop"),
            pytest.param(
                ONE_PER_LINE,
                lambda x: x.insert(0, 0),
                "&L\n  x = 0,\n      1,\n      2,\n      3\n/\n",
                id="one-per-line-prepend",
            ),
            pytest.param("&nml x = 1, 2 /\n", lambda x: x.append(3), "&nml x = 1, 2, 3 /\n", id="single-line-namelist"),
            pytest.param(
                "&L\n  s = 'a' 'b'\n/\n", lambda x: x.append("it's"), "&L\n  s = 'a' 'b' 'it''s'\n/\n", id="strings"
            ),
            pytest.param(
                LEADING_COMMAS,
                lambda x: x.append(5.0),
                "&L\n x = 1.0\n ,   3.0    , 2.0\n , 4.0    , 5.0\n/\n",
                id="leading-comma-append",
            ),
            pytest.param(
                LEADING_COMMAS, lambda x: x.pop(), "&L\n x = 1.0\n ,   3.0    , 2.0\n/\n", id="leading-comma-pop"
            ),
        ],
    )
    def test_layout(self, parser, source, change, written) -> None:
        """Test that line breaks, comments and notation stay, and new elements match."""
        config = parser.parse(source)
        group = next(iter(config))

        change(config[group][next(iter(config[group]))])

        assert str(config) == written
        assert dict(parser.parse(str(config))) == dict(config)

    def test_another_entry_on_the_same_line_is_left_alone(self, parser) -> None:
        """Test that only the list's own entry is rewritten, the line's other one kept."""
        config = parser.parse("&L\n  x = 1, 2, y = 3, 4,\n/\n")
        other = config["L"]["X"]

        config["L"]["Y"].append(5)
        other[0] = 7

        assert str(config) == "&L\n  x = 7, 2, y = 3, 4, 5,\n/\n"

    def test_a_derived_type_component(self, parser) -> None:
        """Test a list that is an entry inside the entry for its type."""
        config = parser.parse("&L\n  a%b = 1, 2\n/\n")

        config["L"]["A"]["B"].append(3)

        assert str(config) == "&L\n  a%b = 1, 2, 3\n/\n"

    def test_a_whole_list_of_another_length(self, parser) -> None:
        """Test that assigning a list matches the old values to keep their places."""
        config = parser.parse("&L\n  x = 1, 2, 3, 4  ! c\n/\n")

        config["L"]["X"] = [1, 4]

        assert str(config) == "&L\n  x = 1, 4  ! c\n/\n"

    @pytest.mark.parametrize(
        ("source", "reason"),
        [
            pytest.param("&L\n  x(2) = 1, 2\n/\n", "array qualifiers", id="qualifier"),
            pytest.param("&L\n  x = 1, , 3\n/\n", "unset", id="skipped"),
            pytest.param("&L\n  x = 1, 2\n  x = 3, 4\n/\n", "more than once", id="assigned-twice"),
            pytest.param("&L\n  x = 3*1\n/\n", "repeat count", id="repeat"),
        ],
    )
    def test_what_cannot_be_resized(self, parser, source, reason) -> None:
        """Test the lists whose values are not written one token apiece in one entry."""
        config = parser.parse(source)

        with pytest.raises(ValueError, match=reason):
            config["L"]["X"].append(9)
        assert str(config) == source


class TestDeleting:
    """Removing an entry, and the line or lines it occupied."""

    def test_a_derived_type_component_then_the_type(self, parser) -> None:
        """Test that the group no longer names the line a component deletion removed.

        Else deleting ``a`` next tries to unlink the line of ``a%b`` again.
        """
        config = parser.parse("&L\n  a%b = 1\n  a%c = 2\n  x = 3\n/\n")

        del config["L"]["A"]["B"]
        assert str(config) == "&L\n  a%c = 2\n  x = 3\n/\n"
        del config["L"]["A"]

        assert str(config) == "&L\n  x = 3\n/\n"
        assert dict(config["L"]) == {"X": 3}

    def test_the_last_component_of_a_nested_type_takes_the_type_with_it(self, parser) -> None:
        """Test that a type left with nothing to write leaves the dict at every level."""
        config = parser.parse("&L\n  a%b%c = 1\n  x = 3\n/\n")

        del config["L"]["A"]["B"]["C"]

        assert str(config) == "&L\n  x = 3\n/\n"
        assert dict(config["L"]) == {"X": 3}

    def test_a_nested_type_emptied_beside_another_component(self, parser) -> None:
        """Test that only the levels the file no longer has leave the dict."""
        config = parser.parse("&L\n  a%b%c = 1\n  a%d = 2\n/\n")

        del config["L"]["A"]["B"]["C"]

        assert str(config) == "&L\n  a%d = 2\n/\n"
        assert dict(config["L"]["A"]) == {"D": 2}

    def test_an_entry_alone_on_its_line_takes_the_line_with_it(self, parser) -> None:
        """Test that the trailing comment goes too: it described the line that has gone.

        A namelist line is an assignment plus an optional comment: it cannot derive less.
        """
        config = parser.parse("&L\n  X = 1  ! note\n  Y = 2\n/\n")
        del config["L"]["X"]
        assert str(config) == "&L\n  Y = 2\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

        shared = parser.parse("&L\n X = 1, Y = 2\n/\n")
        del shared["L"]["X"]
        assert dict(shared["L"]) == {"Y": 2}
        assert dict(parser.parse(str(shared))) == dict(shared)

    def test_every_entry_that_wrote_a_key_is_removed(self, parser) -> None:
        """Test that a key written twice does not reappear the next time the file is read.

        Only the last assignment is in the dict; removing only it left the key in the file.
        """
        config = parser.parse("&L\n  x = 1\n  x = 2\n/\n")

        del config["L"]["X"]

        assert str(config) == "&L\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_an_array_spread_over_lines_loses_every_line(self, parser) -> None:
        """Test that removing an indexed key removes each entry making it up."""
        config = parser.parse("&L\n  latpnt(1)=90.0,\n  latpnt(2)=-65.0,\n  z = 5\n/\n")

        del config["L"]["LATPNT"]

        assert str(config) == "&L\n  z = 5\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_derived_type_goes_when_it_loses_its_last_component(self, parser) -> None:
        """Test that a key with nothing left to write goes from the configuration too.

        An empty namelist group is still a group, so that one stays.
        """
        config = parser.parse("&L\n  grid%nx = 96\n  grid%ny = 72\n  z = 1\n/\n")

        del config["L"]["GRID"]["NX"]
        assert str(config) == "&L\n  grid%ny = 72\n  z = 1\n/\n"

        del config["L"]["GRID"]["NY"]
        assert str(config) == "&L\n  z = 1\n/\n"

        del config["L"]["Z"]
        assert str(config) == "&L\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_merged_derived_type_deletes_every_line_it_occupies(self, parser) -> None:
        """Test that deleting the key removes both of its lines and leaves the rest."""
        config = parser.parse("&L\n  filename%met = 'x'\n  z = 1\n  filename%out = 'y'\n/\n")

        del config["L"]["FILENAME"]

        assert str(config) == "&L\n  z = 1\n/\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_whole_group_can_go_and_the_text_around_it_is_rejoined(self, parser) -> None:
        """Test that removing a group leaves the comments and free text that surrounded it.

        Groups and text alternate in the grammar, so runs left side by side are rejoined.
        """
        config = parser.parse(SAMPLE)

        del config["LIST_B"]

        output = str(config)
        assert "LIST_B" not in output
        assert "! Yet another comment" in output
        assert "This is some random text" in output
        assert dict(parser.parse(output)) == dict(config)

        assert list(config) == ["LIST_A", "LIST_C"]
        del config["LIST_A"]
        del config["LIST_C"]
        assert str(config) == "\n\n! Yet another comment\n This is some random text\n\n\n"
        assert parser.parse(str(config)) == {}

    def test_the_last_group_can_go_and_the_text_around_it_stays(self, parser) -> None:
        """Test that a file left with no group keeps its comments, and can be read back.

        It was written as the empty string, which the parser refused.
        """
        config = parser.parse("! settings for the run\n&g\n a = 1\n/\n! the end\n")

        del config["G"]

        assert str(config) == "! settings for the run\n! the end\n"
        assert parser.parse(str(config)) == {}


class TestRepeatedGroups:
    """A group the file writes more than once, read as one record per occurrence."""

    def test_each_occurrence_is_its_own_block(self, parser) -> None:
        """Test that a group named twice is not merged into one.

        ``READ`` stops at the first group of a name, so no single read sees a merge.
        """
        source = "&L\n V = 1\n/\n&L\n W = 2\n/\n"
        config = parser.parse(source)

        assert [dict(block) for block in config["L"]] == [{"V": 1}, {"W": 2}]
        assert str(config) == source

    def test_a_key_in_both_stays_with_its_own_group(self, parser) -> None:
        """Test that neither occurrence's value is lost when both assign the same key.

        A merge mixes the last value with keys only the first set: no ``READ`` returns that.
        """
        source = "&L\n V = 1\n P = 9\n/\n&L\n V = 2\n/\n"
        config = parser.parse(source)

        assert [dict(block) for block in config["L"]] == [{"V": 1, "P": 9}, {"V": 2}]
        assert str(config) == source

    def test_a_group_written_once_is_not_a_list(self, parser) -> None:
        """Test the usual case is untouched: one occurrence is handed out as a block."""
        config = parser.parse("&L\n V = 1\n/\n")

        assert dict(config["L"]) == {"V": 1}

    def test_one_occurrence_is_edited_on_its_own(self, parser) -> None:
        """Test that writing through one occurrence leaves every other one as it was."""
        config = parser.parse("&L\n V = 1\n/\n&L\n V = 2\n/\n")

        config["L"][1]["V"] = 5

        assert str(config) == "&L\n V = 1\n/\n&L\n V = 5\n/\n"

    def test_an_occurrence_accepts_a_new_key(self, parser) -> None:
        """Test that each occurrence is a real block node, so it has a body to add to.

        A merged block is not in the parse tree, so nothing can be spliced into it.
        """
        config = parser.parse("&L\n V = 1\n/\n&L\n W = 2\n/\n")

        config["L"][0]["Z"] = 7

        assert str(config) == "&L\n V = 1\n Z = 7\n/\n&L\n W = 2\n/\n"

    def test_deleting_the_key_removes_every_occurrence(self, parser) -> None:
        """Test that the group does not come back the next time the file is read."""
        config = parser.parse("&L\n V = 1\n/\n&L\n W = 2\n/\n")

        del config["L"]

        assert str(config) == ""


# =============================================================================
# End to end
# =============================================================================

SAMPLE = """
&LIST_A ! This is a comment
  Var = 4 , ! This is a comment after an assignment
  LIST = 1, 2, 3

! This is another comment

  Float = 1800.0  ,
  COMPLEX = (3.0, 4.0),

  NOVALUE =
/

! Yet another comment
 This is some random text

&LIST_B
  Bool = .true.
  LIST = "a", "b", "c", DOUBLE = 1d-10
  STRING="a string"
  ANOTHER_LIST = 1, 2,
                 3,   ! Comment in line break
                  4, 5, 6
/

&LIST_C
/
"""

SAMPLE_VALUES = {
    "LIST_A": {
        "VAR": 4,
        "LIST": [1, 2, 3],
        "FLOAT": 1800.0,
        "COMPLEX": 3.0 + 4.0j,
        "NOVALUE": None,
    },
    "LIST_B": {
        "BOOL": True,
        "LIST": ["a", "b", "c"],
        "DOUBLE": 1.0e-10,
        "STRING": "a string",
        "ANOTHER_LIST": [1, 2, 3, 4, 5, 6],
    },
    "LIST_C": {},
}

SAMPLE_EDITED = """
&LIST_A ! This is a comment
  Var = 6 , ! This is a comment after an assignment
  LIST = 1, 2, 3

! This is another comment

  Float = 900.0  ,
  COMPLEX = (3.0, 4.0),

  NOVALUE =
  NEWNULL =
  NEWCOMPLEX = (3.0, 4.0)
/

! Yet another comment
 This is some random text

&LIST_B
  Bool = .false.
  LIST = "a", "b", "c", DOUBLE = 1d-10
  STRING="another string"
  ANOTHER_LIST = 1, 2,
                 3,   ! Comment in line break
                  4, 5, 6
  NEWLIST = 1, 2, 3
/

&LIST_C
NEWVAR = 9
/
&NEWNML
A = 1
/
"""


def test_a_whole_file_parses_edits_and_round_trips(parser):
    """Test that the rules above compose, over a file carrying all of them at once.

    It pins what no focused test can: where each new entry lands relative to blank lines
    and terminators, that editing one group leaves the others alone, and that a group
    created from nothing copies the layout of the file it joins.
    """
    config = parser.parse(SAMPLE)
    assert dict(config) == SAMPLE_VALUES

    config["LIST_A"]["VAR"] = 6
    config["LIST_A"]["FLOAT"] = 900.0
    config["LIST_B"]["BOOL"] = False
    config["LIST_B"]["STRING"] = "another string"

    config["LIST_A"]["NEWNULL"] = None
    config["LIST_A"]["NEWCOMPLEX"] = 3.0 + 4.0j
    config["LIST_B"]["NEWLIST"] = [1, 2, 3]
    config["LIST_C"]["NEWVAR"] = 9
    config["NEWNML"] = {"A": 1}

    assert str(config) == SAMPLE_EDITED
    assert dict(parser.parse(str(config))) == dict(config)


@pytest.mark.parametrize(("container", "category", "expected"), canonical_rows("fortran_nml"))
def test_canonical_entry_text(parser, container, category, expected) -> None:
    """Test the text this format writes for a new entry with no neighbour to copy from.

    Byte-exact, and re-parsed in the container it was written for.
    """
    assert_canonical_entry(parser, container, category, expected)


@pytest.mark.parametrize(("container", "category", "depth", "expected"), chain_rows("fortran_nml"))
def test_canonical_chain_entry_text(parser, container, category, depth, expected) -> None:
    """Test the text of a new derived-type component, with no neighbour to copy from."""
    keys = ("A", "B", "C")[:depth]
    assert_canonical_entry(parser, container, category, expected, keys=keys)
