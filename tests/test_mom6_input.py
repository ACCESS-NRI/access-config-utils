# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the MOM6 parameter file format.

Two halves. The first has a test per rule of the grammar, or per assumption its comments
state -- why one whitespace run belongs to the ``eq`` rule, why a block cannot nest.
Grouping them by rule is what makes an untested construct visible as an empty spot rather
than an absence nobody notices.

The second half covers the round trip: reading a file, changing it, and writing it back with
that change and nothing else. Almost every test asserts byte-exact output as well as the
value read, because for this package the text is half the result.

What is worth naming about this format: keys are case-sensitive, a block is delimited
``NAME% … %NAME``, a value is never valueless, and the booleans are ``True`` and ``False``.
"""

from pathlib import Path

import pytest
from conftest import assert_canonical_entry, canonical_rows
from lark.exceptions import UnexpectedInput

from access.config.mom6_input import MOM6InputParser, MOM6OverrideParser


@pytest.fixture(scope="module")
def parser():
    """Fixture instantiating the parser."""
    return MOM6InputParser()


# =============================================================================
# The grammar
# =============================================================================


class TestAssignmentForms:
    """``key_value`` and ``key_list``, the two ways a key is given a value."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [("TEST = 'a'", "a"), ("TEST='a'", "a"), ('TEST = "a"', "a"), ("TEST = 1", 1)],
    )
    def test_a_single_value_is_a_scalar(self, parser, text, expected) -> None:
        """Test ``key_value``: one value reads as the value, not as a list of one."""
        config = parser.parse(text)

        assert config["TEST"] == expected
        assert str(config) == text

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("TEST = 'a','b'", ["a", "b"]),
            ("TEST = 1,2", [1, 2]),
            ("TEST = 1, 2, 3", [1, 2, 3]),
            ("TEST = 1.0, 2.0", [1.0, 2.0]),
        ],
    )
    def test_two_or_more_values_are_a_list(self, parser, text, expected) -> None:
        """Test ``key_list``, whose values are parted by commas.

        One value is a ``key_value``: a scalar and a list are different kinds of entry.
        """
        config = parser.parse(text)

        assert config["TEST"] == expected
        assert str(config) == text

    def test_an_assignment_may_end_the_file_without_a_newline(self, parser) -> None:
        """Test that ``line_end`` is satisfied by the end of the file."""
        assert dict(parser.parse("TEST = 1")) == {"TEST": 1}

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            (" USE_generic_tracer = True\n", {"USE_generic_tracer": True}),
            ("\tA = 1, 2\n", {"A": [1, 2]}),
            ("  B%\n    X = 1\n  %B\n", {"B": {"X": 1}}),
        ],
    )
    def test_an_entry_may_be_indented(self, parser, source, expected) -> None:
        """Test the ``ws*`` that starts every entry, and the line closing a block.

        MOM6 drops the blanks a line starts with; ACCESS-OM3 indents ``USE_generic_tracer``.
        """
        config = parser.parse(source)

        assert dict(config) == expected
        assert str(config) == source


class TestOverride:
    """``override``, the ``#override`` that may open an entry's line."""

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("#override MINIMUM_DEPTH = 10.0\n", {"MINIMUM_DEPTH": 10.0}),
            ("  #override A = 1, 2 !None\n", {"A": [1, 2]}),
            ("#override\tA = 'x'\n", {"A": "x"}),
            ("#override  A = mosaic\n", {"A": "mosaic"}),
            ("KPP%\n#override N = 3\n%KPP\n", {"KPP": {"N": 3}}),
        ],
    )
    def test_an_override_line_gives_the_parameter_after_it(self, parser, source, expected) -> None:
        """Test that the key is the parameter's name, and the directive is written back.

        MOM6 strips ``#override`` and any blanks after it, then reads the line as any other.
        """
        config = parser.parse(source)

        assert dict(config) == expected
        assert str(config) == source


class TestUnusedLines:
    """``unused``, a line that MOM6 skips with a warning, since it names no parameter."""

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("i! === module MOM ===\nVERBOSITY = 9\n", {"VERBOSITY": 9}),
            ("&MOM_memory_nml\n    SYMMETRIC_MEMORY = True\n/\n", {"SYMMETRIC_MEMORY": True}),
            ("KPP%\nstray words\nN = 1\n%KPP\n", {"KPP": {"N": 1}}),
            ("  note 'a b' \"c\" d/e x&y /* c */\n", {}),
            ("seen ! define, undef, #override A\n", {}),
            ("foo #override\n", {}),
            ("foo /* #override x */\n", {}),
            ('foo "a/b"\n', {}),
            ("x */ y\n", {}),
            ("DT_THERM 3600.0\n", {}),
        ],
    )
    def test_a_line_naming_no_parameter_is_kept_and_read_as_nothing(self, parser, source, expected) -> None:
        """Test that such a line is written back as it was, and gives no key.

        ACCESS-OM3 has a stray ``i`` and a namelist group's lines. MOM6 stops on the last
        line, as ``DT_THERM`` is a parameter it reads, which the grammar cannot know.
        """
        config = parser.parse(source)

        assert dict(config) == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        "source",
        [
            "A B = 1\n",
            "foo 'a=b'\n",
            'foo "a=b"\n',
            "foo 'a%b'\n",
            "foo%bar\n",
            "#define DT 900\n",
            "#undef USE_X\n",
            "foo define X\n",
            "#override X\n",
            "foo 'never closed\n",
            "foo 'a!b'\n",
            'foo "a!b"\n',
            'foo "a%b"\n',
            'foo "a/*b"\n',
            "foo 'a//b'\n",
            "foo // c\n",
            "foo &\nDT = 1\n",
            "foo \\\nDT = 1\n",
            "foo & ! c\nDT = 1\n",
        ],
    )
    def test_a_line_mom6_reads_in_another_way_is_refused(self, parser, source) -> None:
        """Test that a line MOM6 reads, or always stops on, is not skipped.

        An assignment or a block, a directive, a quote never closed once the comment is
        gone, an unread ``//`` comment, and a line continued on the next, which MOM6 joins.
        """
        with pytest.raises(UnexpectedInput):
            parser.parse(source)


class TestBlocks:
    """``key_block``: ``NAME%`` opens a block and ``%NAME`` closes it."""

    def test_a_block_holds_its_own_entries(self, parser) -> None:
        """Test that the entries between the delimiters belong to the block."""
        source = "TEST%\na=1\nb = 2, 3\n%TEST\n"
        config = parser.parse(source)

        assert dict(config["TEST"]) == {"a": 1, "b": [2, 3]}
        assert str(config) == source

    def test_a_block_may_be_empty(self, parser) -> None:
        """Test that a block with no entries is still a block."""
        source = "B%\n%B\n"
        config = parser.parse(source)

        assert dict(config) == {"B": {}}
        assert str(config) == source

    def test_a_block_may_hold_a_comment(self, parser) -> None:
        """Test that ``block`` admits an ``empty_line``, which is what carries a comment."""
        source = "TEST%\na=1\n ! Comment\n%TEST\n"
        config = parser.parse(source)

        assert dict(config["TEST"]) == {"a": 1}
        assert str(config) == source

    def test_entries_may_follow_a_block(self, parser) -> None:
        """Test that a block does not swallow what comes after it."""
        source = "B%\nx=1\n%B\nY = 2\n"
        config = parser.parse(source)

        assert dict(config) == {"B": {"x": 1}, "Y": 2}
        assert str(config) == source

    def test_a_block_does_not_nest(self, parser) -> None:
        """Test that ``block`` admits only assignments and blank lines, never a block.

        MOM6 has one level of grouping: a block inside a block is refused, not misread.
        """
        with pytest.raises(UnexpectedInput):
            parser.parse("B%\nC%\nx=1\n%C\n%B\n")

    def test_the_closing_name_is_not_checked_against_the_opening_one(self, parser) -> None:
        """Test the leniency in ``key_block``: the closing ``key`` is unconstrained.

        ``B% … %C`` parses with the opening name: leniency, and nothing is lost.
        """
        source = "B%\nx=1\n%C\n"
        config = parser.parse(source)

        assert dict(config) == {"B": {"x": 1}}
        assert str(config) == source


class TestValueTypes:
    """The five alternatives of ``?value``: bool, integer, float, string and a bare word."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("True", True),
            ("False", False),
            ("1", 1),
            ("-5", -5),
            ("1800.0", 1800.0),
            ("1e-10", 1e-10),
            ("1.5e-3", 0.0015),
            ("'a'", "a"),
            ('"a"', "a"),
            ("'a b'", "a b"),
            ("'2*3'", "2*3"),
            ("mosaic", "mosaic"),
            ("MatchGradient", "MatchGradient"),
            ("_x1", "_x1"),
            ("Truex", "Truex"),
            ("tea", "tea"),
            ("ocean_hgrid.nc", "ocean_hgrid.nc"),
            ("cfc_atm_20230310.nc", "cfc_atm_20230310.nc"),
            ("t.nc", "t.nc"),
            ("a.", "a."),
            ("Z*", "Z*"),
            ("T*", "T*"),
        ],
    )
    def test_each_value_type_reads_and_writes_back_unchanged(self, parser, text, expected) -> None:
        """Test one case per value type.

        Booleans are ``True``/``False`` only, a string may hold a ``*``, and a word without
        quotes is a string, as MOM6 reads ``GRID_CONFIG = mosaic``, a file name and ``Z*``.
        """
        source = f"A = {text}\n"
        config = parser.parse(source)

        assert config["A"] == expected
        assert str(config) == source

    def test_a_list_may_hold_unquoted_words(self, parser) -> None:
        """Test that a word is parted from the next value by a comma, as MOM6 splits it."""
        source = "A = a,b, 1\n"
        config = parser.parse(source)

        assert config["A"] == ["a", "b", 1]
        assert str(config) == source


class TestKeyCase:
    """Keys are case-sensitive, so two spellings of a key are two entries."""

    def test_two_spellings_of_a_key_are_two_entries(self, parser) -> None:
        """Test that case is significant, so ``A`` and ``a`` do not collide."""
        source = "A = 1\na = 2\n"
        config = parser.parse(source)

        assert dict(config) == {"A": 1, "a": 2}
        assert str(config) == source

    def test_a_key_is_matched_exactly(self, parser) -> None:
        """Test that looking a key up in the wrong case does not find it."""
        config = parser.parse("Var2 = 2\n")

        assert config["Var2"] == 2
        assert "VAR2" not in config


class TestCommentsAndBlankLines:
    """``fortran_comment``, ``empty_line`` and the ``line_end`` that carries them."""

    @pytest.mark.parametrize(
        "source",
        [
            "A = 1 ! after an assignment\n",
            "A = 1! with no space before it\n",
            "! on a line of its own\nA = 1\n",
            "\n\nA = 1\n\n",
            "  ! an indented comment\nA = 1\n",
            "! just a comment\n",
            "",
        ],
    )
    def test_a_comment_or_a_blank_line_survives_untouched(self, parser, source) -> None:
        """Test every position a comment may take, and a file that is nothing but comment.

        A blank line and a comment-only line are one rule, told apart by a comment node.
        """
        assert str(parser.parse(source)) == source

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("/* A comment\n   over two lines */\nDT = 1800.0\n", {"DT": 1800.0}),
            ("/* one line */\nA = 1\n", {"A": 1}),
            ("A = 1 /* after a value */\n", {"A": 1}),
            ("A = mosaic/* touching it\n", {"A": "mosaic"}),
            ("A = Z*/* touching it\n", {"A": "Z*"}),
            ("A = 1 /* opens nothing\nB = 2\n", {"A": 1, "B": 2}),
            ("/* a */ A = 1\nB = 2\n", {"B": 2}),
            ("  /* x\nA = 1 ! */\nB = 2\n", {"B": 2}),
            ("/* x\n */ A = 1\nB = 2\n", {"B": 2}),
            ("/* a\n*/\nA = 1\n/* b\n*/\n", {"A": 1}),
            ("B%\n/* x\nX = 1 */\nY = 2\n%B\n", {"B": {"Y": 2}}),
        ],
    )
    def test_a_c_style_comment_is_skipped_as_mom6_skips_it(self, parser, source, expected) -> None:
        """Test both forms of C-style comment, and what each takes in.

        After an entry ``/*`` ends the line; on a line of its own it runs to the end of the
        first line holding ``*/``, assignments and all, as ``MOM_file_parser`` drops them.
        """
        config = parser.parse(source)

        assert dict(config) == expected
        assert str(config) == source

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("! Disabled: /* the next line\n   breaks restarts\nDT = 1\n*/\nB = 2\n", {"B": 2}),
            ("  ! see /* here\nDT = 1 */ C = 3\nB = 2\n", {"B": 2}),
            ("! a //* b\nA = 1\n*/\nB = 2\n", {"B": 2}),
            ("B%\n! x /* y\nX = 1 */\nY = 2\n%B\n", {"B": {"Y": 2}}),
            ("! a /* b */ c /* d\nA = 1\n", {"A": 1}),
            ("A = 1 ! a /* b\nX = 2\n*/\nB = 2\n", {"A": 1, "X": 2, "B": 2}),
        ],
    )
    def test_a_bang_comment_opens_a_c_style_comment_as_in_mom6(self, parser, source, expected) -> None:
        """Test that a ``!`` comment with a line to itself opens one at its first ``/*``.

        MOM6 opens one there if no ``*/`` follows on the line, and only on a line with
        nothing before its comment: after an entry, the ``*/`` line is one it skips.
        """
        config = parser.parse(source)

        assert dict(config) == expected
        assert str(config) == source


class TestRejected:
    """Input this format refuses, rather than reading as something else."""

    @pytest.mark.parametrize(
        "source",
        [
            "TEST = true",
            "TEST = false",
            "TEST = T",
            "TEST = f",
            "TEST = T.",
            "TEST = True.",
            "TEST = a-b",
            "TEST = .nc",
            "TEST = 1.nc",
            "TEST = *Z",
            "%TEST\na=1\n%TEST",
            "TEST%\na=1\nTEST%",
            "BLOCK%\n TEST ='a'",
            "#overrideTEST = 1\n",
            "#Override TEST = 1\n",
            "TEST = 1 #override A = 2\n",
            "#override define TEST\n",
            "#define TEST 1\n",
            "/* never closed\nTEST = 1\n",
            "! /* never closed\nTEST = 1\n",
        ],
    )
    def test_malformed_input_raises(self, parser, source) -> None:
        """Test that each of these raises rather than parsing.

        ``#override`` opens its line and a blank follows it, as MOM6 requires, and the
        define forms are not read. An unquoted word is not a logical's spelling and holds
        only what a name, a file name or ``Z*`` does, and MOM6 stops on a C-style comment
        never closed.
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
            ("crlf line endings", "A = 1\r\n"),
            ("no trailing newline", "A = 1"),
            ("tab whitespace", "A\t=\t1\n"),
            ("trailing blank line", "A = 1\n\n"),
            ("whitespace-only line", "A = 1\n  \n"),
            ("empty file", ""),
        ],
    )
    def test_the_shape_of_the_file_survives(self, parser, name, source) -> None:
        """Test the line and whitespace forms the terminals admit.

        CRLF files keep their carriage returns, and a missing final newline stays missing.
        """
        assert str(parser.parse(source)) == source


class TestAssignmentSpacing:
    """The ``eq`` rule: whitespace is written back on the side of "=" it came from."""

    @pytest.mark.parametrize("source", ["A = 1\n", "A= 1\n", "A =1\n", "A=1\n", "A  =  1\n"])
    def test_whitespace_stays_on_its_own_side(self, parser, source) -> None:
        """Test that the position of a single whitespace run survives.

        Lark drops the "=" literal, so the reconstructor guessed: "A= 1" came back "A =1".
        """
        assert str(parser.parse(source)) == source

    @pytest.mark.parametrize("source", ["A = 1 ,2\n", "A = 1 , 2,3\n", "A = 1,2\n"])
    def test_whitespace_stays_on_its_side_of_a_comma(self, parser, source) -> None:
        """Test that a list's blanks are written back where they were around each ",".

        Lark drops the "," literal, so the reconstructor put "1 ,2" back as "1, 2".
        """
        assert str(parser.parse(source)) == source


class TestEditingAValue:
    """Writing a value back into the file, changing that and nothing else."""

    def test_a_scalar_rewrites_only_its_own_token(self, parser) -> None:
        """Test that the rest of the line, including a comment, is left alone."""
        config = parser.parse("A = 1  ! note\nB = 2\n")

        config["A"] = 7

        assert str(config) == "A = 7  ! note\nB = 2\n"

    def test_an_unquoted_word_stays_unquoted(self, parser) -> None:
        """Test that a word is written over as a word, in a scalar and in a list."""
        config = parser.parse(" A = mosaic ! grid\nB = a, b\n")

        config["A"] = "MatchGradient"
        config["B"] = ["c", "d"]

        assert str(config) == " A = MatchGradient ! grid\nB = c, d\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_an_unquoted_file_name_takes_another(self, parser) -> None:
        """Test that a word holding a dot is written over as one, without quotes."""
        config = parser.parse("GRID_FILE = ocean_hgrid.nc\nGRID_CONFIG = mosaic\n")

        config["GRID_FILE"] = "ocean_hgrid_v2.nc"
        config["GRID_CONFIG"] = "cartesian.v2"

        assert str(config) == "GRID_FILE = ocean_hgrid_v2.nc\nGRID_CONFIG = cartesian.v2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_word_holding_a_star_is_written_over_as_one(self, parser) -> None:
        """Test that ``Z*`` takes another word, and a word takes ``Z*``, without quotes."""
        config = parser.parse("REGRIDDING_COORDINATE_MODE = Z*\nB = ZSTAR\n")

        config["REGRIDDING_COORDINATE_MODE"] = "ZSTAR"
        config["B"] = "Z*"

        assert str(config) == "REGRIDDING_COORDINATE_MODE = ZSTAR\nB = Z*\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize("value", ["two words", "true", "T", "T.", "a-b", ".b", "*b", "a/b", ""])
    def test_an_unquoted_word_takes_only_a_word(self, parser, value) -> None:
        """Test that a string with no unquoted spelling is refused, and nothing changes.

        Written bare, ``true`` would read back as no string at all.
        """
        config = parser.parse("A = mosaic\n")

        with pytest.raises(TypeError):
            config["A"] = value

        assert str(config) == "A = mosaic\n"

    def test_a_value_inside_a_block_reaches_its_own_line(self, parser) -> None:
        """Test that editing through a block writes to the entry, not to the block."""
        source = "B%\nX = 1\nY = 2\n%B\n"
        config = parser.parse(source)

        config["B"]["Y"] = 9

        assert str(config) == "B%\nX = 1\nY = 9\n%B\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_whole_list_may_be_replaced(self, parser) -> None:
        """Test that a list is rewritten through the nodes backing its elements."""
        config = parser.parse("A = 1,2,3\n")

        config["A"] = [4, 5, 6]

        assert str(config) == "A = 4,5,6\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_whole_number_given_for_a_real_is_a_real(self, parser) -> None:
        """Test ``DT = 900.0`` given ``10``, as a YAML file gives a time step."""
        config = parser.parse("DT = 900.0                      !   [s]\nDTS = 1.0, 2.0\n")

        config["DT"] = 10
        config["DTS"] = [3, 4, 5]

        assert str(config) == "DT = 10.0                      !   [s]\nDTS = 3.0, 4.0, 5.0\n"
        assert (config["DT"], config["DTS"]) == (10.0, [3.0, 4.0, 5.0])


class TestResizingAList:
    """A list that grows or shrinks."""

    def test_a_list_in_a_block(self, parser) -> None:
        """Test that a new first element is spaced like the rest."""
        config = parser.parse("KPP%\nC = 4, 5\n%KPP\n")

        config["KPP"]["C"].insert(0, 0)

        assert str(config) == "KPP%\nC = 0, 4, 5\n%KPP\n"
        assert dict(parser.parse(str(config))) == dict(config)


class TestAddingAnEntry:
    """Writing a key the file does not have, in the format's own syntax."""

    def test_a_c_comment_is_not_copied_with_the_entry_above(self, parser) -> None:
        """Test that a new key copies the parameter above, but not its ``/* */`` comment."""
        config = parser.parse("A = 1 /* x */\n")

        config["B"] = 2

        assert str(config) == "A = 1 /* x */\nB = 2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_is_never_indented(self, parser) -> None:
        """Test that the indentation of a blank line is not copied.

        The file ends with a whitespace-only line; only an entry's indentation is read.
        """
        config = parser.parse("BOOL = True\n  \n")

        config["NEW"] = 1

        # The new entry follows the last assignment, so it precedes the trailing blank line.
        assert str(config) == "BOOL = True\nNEW = 1\n  \n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_is_indented_like_the_entry_above(self, parser) -> None:
        """Test that an indented entry lends its indent, at the top level and in a block.

        A new parameter goes after the block, copying the parameter above it whole.
        """
        config = parser.parse(" A = 1\n  B%\n    X = 1\n  %B\n")

        config["C"] = 2
        config["B"]["Y"] = 3

        assert str(config) == " A = 1\n  B%\n    X = 1\n    Y = 3\n  %B\n C = 2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_string_is_quoted_after_an_unquoted_one(self, parser) -> None:
        """Test that a word above does not make a new string a word.

        ``string`` comes before ``mom6_word`` in the registry.
        """
        config = parser.parse("A = mosaic\n")

        config["B"] = "x"
        config["C"] = ["y", "z"]

        assert str(config) == 'A = mosaic\nB = "x"\nC = "y", "z"\n'
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_lands_after_a_c_style_comment(self, parser) -> None:
        """Test that a C-style comment on lines of its own is stepped over."""
        config = parser.parse("A = 1\n/* x\n y */\n")

        config["B"] = 2

        assert str(config) == "A = 1\n/* x\n y */\nB = 2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_string_is_quoted_like_its_neighbour(self, parser) -> None:
        """Test that the quote character of the entry above is copied."""
        config = parser.parse("A = 'x'\n")

        config["B"] = "y"

        assert str(config) == "A = 'x'\nB = 'y'\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_block_copies_the_spacing_of_the_block_above(self, parser) -> None:
        """Test what carries over to a block created by an assignment.

        The new block has no entry above it, so only the spacing around ``=`` carries over.
        """
        config = parser.parse("BLK%\nX=1\n%BLK\n")

        config["NEWBLK"] = {"Y": 2}

        assert str(config) == "BLK%\nX=1\n%BLK\nNEWBLK%\nY=2\n%NEWBLK\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_lands_after_a_line_mom6_skips(self, parser) -> None:
        """Test that a skipped line after the last parameter is stepped over like a comment.

        The new parameter goes after the namelist group's ``/``, not inside the group.
        """
        config = parser.parse("A = 1\n&MOM_memory_nml\nB = 2\n/\n")

        config["C"] = 3

        assert str(config) == "A = 1\n&MOM_memory_nml\nB = 2\n/\nC = 3\n"

    def test_a_new_key_lands_after_a_parameter_s_documentation(self, parser) -> None:
        """Test that a new key does not land inside a comment run.

        MOM6 documents nearly every parameter in a comment that carries on below its line.
        """
        config = parser.parse("DT = 900.0  ! [s]\n            ! The dynamics time step.\n")

        config["NEW"] = 1

        assert str(config) == "DT = 900.0  ! [s]\n            ! The dynamics time step.\nNEW = 1\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_in_a_block_stops_at_the_closing_delimiter(self, parser) -> None:
        """Test that the comment run is stepped over but ``%BLK`` is not."""
        config = parser.parse("BLK%\nA = 1  ! what A is\n ! ...continued\n%BLK\n")

        config["BLK"]["B"] = 2

        assert str(config) == "BLK%\nA = 1  ! what A is\n ! ...continued\nB = 2\n%BLK\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_what_a_mom6_input_file_cannot_express(self, parser) -> None:
        """Test the additions the format has no syntax for."""
        config = parser.parse("A = 1\n")

        # The grammar has no valueless assignment, and no complex or path value type.
        with pytest.raises(TypeError):
            config["Z"] = None
        with pytest.raises(TypeError):
            config["Z"] = 1 + 2j
        with pytest.raises(TypeError):
            config["Z"] = Path("/x/y")

        # Blocks do not nest.
        config = parser.parse("B%\nX = 1\n%B\n")
        with pytest.raises(TypeError):
            config["B"]["N"] = {"Y": 1}

        assert str(config) == "B%\nX = 1\n%B\n"


class TestDeleting:
    """Removing an entry, and the line or lines it occupied."""

    def test_deleting_everything_keeps_the_text_that_is_not_an_entry(self, parser) -> None:
        """Test that comments and blank lines are genuinely part of the file.

        A configuration with no entries left is not the same thing as an empty file.
        """
        config = parser.parse("A = 1\n\n  ! keep me\n\nB = 2\n")

        for key in list(config):
            del config[key]

        assert str(config) == "\n  ! keep me\n\n"
        assert dict(parser.parse(str(config))) == {}

        # Adding a key back does not resurrect anything: the text was never hidden.
        config["C"] = 3
        assert str(config) == "C = 3\n\n  ! keep me\n\n"

    def test_deleting_an_entry_keeps_the_lines_mom6_skips(self, parser) -> None:
        """Test that the lines around a deleted parameter stay, as comments do."""
        config = parser.parse("&MOM_memory_nml\nB = 2\n/\n")

        del config["B"]

        assert str(config) == "&MOM_memory_nml\n/\n"

    def test_every_entry_that_wrote_a_key_is_removed(self, parser) -> None:
        """Test that a key assigned twice does not reappear the next time it is read.

        Only the last assignment is in the dict; removing only its entry left the others.
        """
        config = parser.parse("A = 1\nA = 2\nB = 3\n")
        assert dict(config) == {"A": 2, "B": 3}

        del config["A"]

        assert str(config) == "B = 3\n"
        assert dict(parser.parse(str(config))) == dict(config)


class TestOverrideLines:
    """An entry whose line opens with ``#override``, as in a ``MOM_override``."""

    def test_an_edit_keeps_the_directive(self, parser) -> None:
        """Test that a new value, a longer list and a rename all keep ``#override``."""
        config = parser.parse("#override A = 1 ! c\n#override B = 1, 2\n")

        config["A"] = 2
        config["B"].append(3)
        config.rename("A", "C")

        assert str(config) == "#override C = 2 ! c\n#override B = 1, 2, 3\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_copies_the_directive_of_the_line_above(self, parser) -> None:
        """Test that a new parameter copies the one above, ``#override`` and all."""
        config = parser.parse("A = 1\n#override B = 2\n")

        config["C"] = 3

        assert str(config) == "A = 1\n#override B = 2\n#override C = 3\n"

    def test_a_new_key_copies_the_nearest_parameter_of_its_kind(self, parser) -> None:
        """Test that a single value copies a single value, and a list a list.

        The new single value copies the override past the plain list below it.
        """
        config = parser.parse("#override A = 1\nB = 1, 2\n")

        config["C"] = 3
        config["D"] = [4, 5]

        assert str(config) == "#override A = 1\nB = 1, 2\n#override C = 3\nD = 4, 5\n"

    @pytest.mark.parametrize(
        ("parser_class", "written"),
        [(MOM6InputParser, "DIAG_COORDS = 'a', 'b'\n"), (MOM6OverrideParser, "#override DIAG_COORDS = 'a', 'b'\n")],
        ids=["input", "override"],
    )
    def test_a_new_list_after_single_values_has_no_list_to_copy(self, parser_class, written) -> None:
        """Test that a list among single overrides is written as the parser declares a list.

        Only ``MOM6OverrideParser`` writes the directive that a ``MOM_override`` needs.
        """
        config = parser_class().parse("#override DT = 900.0\n")

        config["DIAG_COORDS"] = ["a", "b"]

        assert str(config) == "#override DT = 900.0\n" + written.replace("'", '"')

    def test_deleting_removes_the_whole_line(self, parser) -> None:
        """Test that the directive goes with the entry it opens."""
        config = parser.parse("#override A = 1\nB = 2\n")

        del config["A"]

        assert str(config) == "B = 2\n"

    def test_a_parameter_given_twice_is_read_as_its_last_line(self, parser) -> None:
        """Test the known limit: the last line is read, even where an earlier one overrides.

        MOM6 takes the ``#override`` line wherever it is, and ignores the plain one after.
        """
        assert dict(parser.parse("#override A = 1\nA = 2\n")) == {"A": 2}

    def test_an_empty_override_file_is_given_override_lines(self) -> None:
        """Test that ``MOM6OverrideParser`` writes ``#override`` with nothing to copy.

        A ``MOM_override`` of comments only is what most ACCESS-OM3 configurations ship.
        """
        config = MOM6OverrideParser().parse("! Overrides of MOM_input\n")

        config["DT"] = 900.0
        config["KPP"] = {"N_SMOOTH": 2}

        assert str(config) == "! Overrides of MOM_input\n#override DT = 900.0\nKPP%\n#override N_SMOOTH = 2\n%KPP\n"
        assert dict(MOM6OverrideParser().parse(str(config))) == dict(config)


# =============================================================================
# End to end
# =============================================================================

SAMPLE = """
BOOL = True ! This is a comment
FLOAT1 = 1800.0

  ! This is another comment

FLOAT2 = 1e-10
VAR1="test"
Var2 = 2
BLOCK%
BVAR = 4
 ! A comment inside a block
BLIST = 1,2,3
%BLOCK ! Yet another comment

List = 'a','b','c'
"""

SAMPLE_VALUES = {
    "BOOL": True,
    "FLOAT1": 1800.0,
    "FLOAT2": 1e-10,
    "VAR1": "test",
    "Var2": 2,
    "BLOCK": {"BVAR": 4, "BLIST": [1, 2, 3]},
    "List": ["a", "b", "c"],
}

SAMPLE_EDITED = """
BOOL = True ! This is a comment
FLOAT1 = 900.0

  ! This is another comment

FLOAT2 = 1e-10
VAR1="replaced"
Var2 = 2
BLOCK%
BVAR = 32
 ! A comment inside a block
BLIST = 1,2,3
BNEW = 2
%BLOCK ! Yet another comment

List = 'a','b','c'
NEW1 = 1
NEWLIST = 1,2
NEWBOOL = True
NEWBLOCK%
X = 1
%NEWBLOCK
"""


def test_a_whole_file_parses_edits_and_round_trips(parser):
    """Test that the rules above compose, over a file carrying all of them at once.

    It pins what no focused test can: where each new entry lands, and that editing one
    entry leaves every other line alone.
    """
    config = parser.parse(SAMPLE)
    assert dict(config) == SAMPLE_VALUES

    config["VAR1"] = "replaced"
    config["FLOAT1"] = 900.0
    config["BLOCK"]["BVAR"] = 32

    config["BLOCK"]["BNEW"] = 2
    config["NEW1"] = 1
    config["NEWLIST"] = [1, 2]
    # This format spells its booleans ``True`` and ``False``.
    config["NEWBOOL"] = True
    config["NEWBLOCK"] = {"X": 1}

    assert str(config) == SAMPLE_EDITED
    assert dict(parser.parse(str(config))) == dict(config)


@pytest.mark.parametrize(("container", "category", "expected"), canonical_rows("mom6_input"))
def test_canonical_entry_text(parser, container, category, expected) -> None:
    """Test the text this format writes for a new entry with no neighbour to copy from.

    Byte-exact, and re-parsed in the container it was written for.
    """
    assert_canonical_entry(parser, container, category, expected)


@pytest.mark.parametrize(("container", "category", "expected"), canonical_rows("mom6_override"))
def test_canonical_override_entry_text(container, category, expected) -> None:
    """Test the text ``MOM6OverrideParser`` writes for a new entry, with ``#override``."""
    assert_canonical_entry(MOM6OverrideParser(), container, category, expected)
