# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Rose configuration file format.

Two halves. The first has a test per rule of the grammar, or per assumption its comments
state -- what a value is, how it goes on over the lines below it, which section the comment
above a header belongs to. Grouping them by rule is what makes an untested construct visible
as an empty spot rather than an absence nobody notices. What a file reads as is checked
against what ``ConfigLoader.load`` of Rose 2019.01 reads, which the module docstring of
``rose_conf`` sums up.

The second half covers the round trip: reading a file, changing it, and writing it back with
that change and nothing else. Almost every test asserts byte-exact output as well as the
value read, because for this package the text is half the result.

What is worth naming about this format: every value is a string, a section runs until the
next header, and the marks of an ignored setting are part of its key. The samples are made
up, in the shape of the files of a Unified Model suite.
"""

from unittest.mock import patch

import pytest
from conftest import TEXT_VALUES, assert_canonical_entry, canonical_rows
from lark.exceptions import UnexpectedInput

from access.config.config_store import ConfigStore
from access.config.grammar_values import UnsupportedEntryError
from access.config.rose_conf import RoseConfig, RoseConfParser


@pytest.fixture(scope="module")
def parser() -> RoseConfParser:
    """Fixture instantiating the parser."""
    return RoseConfParser()


# =============================================================================
# The grammar
# =============================================================================


class TestSettings:
    """``key_value`` and ``key_null``, a key and the text after its equals sign."""

    def test_an_equals_assigns_the_rest_of_the_line(self, parser) -> None:
        """Test that a value is text, whatever it looks like: a number stays a string."""
        source = "MAIN_ATM_PROCX=24\nMAIN_CLOCK='PT1H10M'\nltimer=.true.\n"
        config = parser.parse(source)

        assert dict(config) == {"MAIN_ATM_PROCX": "24", "MAIN_CLOCK": "'PT1H10M'", "ltimer": ".true."}
        assert str(config) == source

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("*=/scratch/tm70/x", "*=/scratch/tm70/x"),
            ("1 # not a comment", "1 # not a comment"),
            ("#not a comment either", "#not a comment either"),
            ("a=b", "a=b"),
            ("18,16", "18,16"),
            ("$HOME/cylc-run", "$HOME/cylc-run"),
        ],
    )
    def test_a_value_keeps_every_character(self, parser, text, expected) -> None:
        """Test that a value runs to the end of its line, ``=`` and ``#`` included.

        Only a ``#`` that starts a line is a comment.
        """
        source = f"root-dir={text}\n"
        config = parser.parse(source)

        assert config["root-dir"] == expected
        assert str(config) == source

    def test_a_value_is_trimmed(self, parser) -> None:
        """Test that the blanks around a value are not part of it, as Rose strips them."""
        source = "A =  1 2  \n"
        config = parser.parse(source)

        assert config["A"] == "1 2"
        assert str(config) == source

    def test_a_setting_before_the_first_section_is_top_level(self, parser) -> None:
        """Test that the settings above every header belong to no section."""
        source = "root-dir=*=/x\n[jinja2:suite.rc]\nA=1\n"
        config = parser.parse(source)

        assert dict(config) == {"root-dir": "*=/x", "jinja2:suite.rc": {"A": "1"}}
        assert str(config) == source

    @pytest.mark.parametrize("key", ["root-dir{share}", "prune{log}", "MAIN_ATM_PROCX", "rg01_rs01_m01_nproc", "meta"])
    def test_a_key_is_not_an_identifier(self, parser, key) -> None:
        """Test that a key holds anything but whitespace and an equals sign."""
        source = f"{key}=x\n"
        config = parser.parse(source)

        assert config[key] == "x"
        assert str(config) == source

    def test_a_setting_with_nothing_after_the_equals_is_null(self, parser) -> None:
        """Test ``key_null``: ``KEY=`` reads as ``None``, the empty string Rose reads."""
        source = "A=\nB =  \n"
        config = parser.parse(source)

        assert dict(config) == {"A": None, "B": None}
        assert str(config) == source

    def test_a_key_written_twice_keeps_the_last_value(self, parser) -> None:
        """Test that the later of two settings of a key is the one read, as in Rose."""
        source = "A=1\nA=2\n"
        config = parser.parse(source)

        assert config["A"] == "2"
        assert str(config) == source


class TestSections:
    """``key_block``: a header starts a section, which runs until the next one."""

    def test_a_section_holds_the_settings_up_to_the_next_header(self, parser) -> None:
        """Test that nothing closes a section: the next header ends it."""
        source = "[a]\nx=1\ny=2\n[b]\nz=3\n"
        config = parser.parse(source)

        assert dict(config) == {"a": {"x": "1", "y": "2"}, "b": {"z": "3"}}
        assert str(config) == source

    @pytest.mark.parametrize(
        "name",
        [
            "jinja2:suite.rc",
            "namelist:nlsizes",
            "namelist:items(abc123)",
            "file:app/um/input.nml",
            "env",
            "ana:grepper.FilePattern(A test of one)",
            "namelist:x=y",
        ],
    )
    def test_a_section_name_is_not_an_identifier(self, parser, name) -> None:
        """Test names holding colons, brackets, slashes, blanks and an equals sign."""
        source = f"[{name}]\nk=v\n"
        config = parser.parse(source)

        assert dict(config) == {name: {"k": "v"}}
        assert str(config) == source

    def test_a_section_may_be_empty(self, parser) -> None:
        """Test that a header followed by nothing is still a section."""
        source = "[a]\n\n[b]\n"
        config = parser.parse(source)

        assert dict(config) == {"a": {}, "b": {}}
        assert str(config) == source

    def test_a_section_written_twice_reads_as_one(self, parser) -> None:
        """Test that the settings of both are read, the later value of a key winning."""
        source = "[a]\nx=1\ny=2\n[b]\n[a]\nx=3\n"
        config = parser.parse(source)

        assert dict(config["a"]) == {"x": "3", "y": "2"}
        assert str(config) == source

    def test_no_key_can_be_added_to_a_section_written_twice(self, parser) -> None:
        """Test that a key has nowhere to go in a section written in two places."""
        source = "[a]\nx=1\n[a]\ny=2\n"
        config = parser.parse(source)

        with pytest.raises(UnsupportedEntryError):
            config["a"]["z"] = "3"

        assert str(config) == source


class TestContinuationLines:
    """``rose_text``: a value goes on over the indented lines below it."""

    def test_an_indented_line_continues_the_value(self, parser) -> None:
        """Test that each continuation line is trimmed and joined after a line break."""
        source = "[jinja2:suite.rc]\nSITES='nci',\n      'other'  \nNEXT=1\n"
        config = parser.parse(source)

        assert dict(config["jinja2:suite.rc"]) == {"SITES": "'nci',\n'other'", "NEXT": "1"}
        assert str(config) == source

    def test_one_leading_equals_is_dropped_and_the_blanks_after_it_kept(self, parser) -> None:
        """Test the equals sign that keeps the blanks a continuation line starts with."""
        source = "meta=line 1\n    =    line 2\n    ==line 3\n"
        config = parser.parse(source)

        assert config["meta"] == "line 1\n    line 2\n=line 3"
        assert str(config) == source

    def test_a_bare_equals_is_an_empty_line(self, parser) -> None:
        """Test that a continuation line of a lone equals sign adds an empty line."""
        source = "meta=one\n   =\n   =three\n"
        config = parser.parse(source)

        assert config["meta"] == "one\n\nthree"
        assert str(config) == source

    def test_blank_and_comment_lines_do_not_end_a_value(self, parser) -> None:
        """Test that the lines between two continuation lines add nothing to the value."""
        source = "root-dir=hpc*=$WORKDIR\n\n  # elsewhere\n# not indented\n        =*=$DATADIR\n"
        config = parser.parse(source)

        assert config["root-dir"] == "hpc*=$WORKDIR\n*=$DATADIR"
        assert str(config) == source

    def test_a_value_may_start_on_a_continuation_line(self, parser) -> None:
        """Test a setting whose own line ends at the equals sign, its value below it."""
        source = "root-dir=\n    =*=/scratch\n"
        config = parser.parse(source)

        assert config["root-dir"] == "\n*=/scratch"
        assert str(config) == source

    def test_an_indented_header_continues_a_value(self, parser) -> None:
        """Test that any indented line after a setting continues it, as Rose reads one."""
        source = "x=1\n  [s]\n"
        config = parser.parse(source)

        assert dict(config) == {"x": "1\n[s]"}
        assert str(config) == source


class TestIgnoredState:
    """``!`` and ``!!``, which mark a setting or a section ignored."""

    def test_the_marks_are_part_of_the_key(self, parser) -> None:
        """Test that a setting and a section keep their marks in their keys."""
        source = "[jinja2:suite.rc]\n!!MAIN_IOS_NPROC=0\n!USER_SET=1\n[!namelist:x]\na=1\n[!!namelist:y]\n"
        config = parser.parse(source)

        assert dict(config) == {
            "jinja2:suite.rc": {"!!MAIN_IOS_NPROC": "0", "!USER_SET": "1"},
            "!namelist:x": {"a": "1"},
            "!!namelist:y": {},
        }
        assert str(config) == source

    def test_an_ignored_setting_is_not_the_setting(self, parser) -> None:
        """Test that a setting Rose ignores is not found under the key Rose would use."""
        config = parser.parse("[s]\n!!A=0\n")

        assert "A" not in config["s"]
        assert "!!A" in config["s"]

    def test_a_new_key_does_not_copy_the_marks_of_its_neighbour(self, parser) -> None:
        """Test that a setting added beside an ignored one is a setting in use.

        The neighbour is copied with its key replaced, and the marks are part of the key.
        """
        config = parser.parse("[s]\n!!A=0\n")

        config["s"]["A"] = "4"

        assert str(config) == "[s]\n!!A=0\nA=4\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_section_does_not_copy_the_marks_of_its_neighbour(self, parser) -> None:
        """Test that a section added after an ignored one is a section in use."""
        config = parser.parse("[!s]\nk=0\n")

        config["t"] = {"a": "1"}

        assert str(config) == "[!s]\nk=0\n[t]\na=1\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_an_ignored_setting_can_be_added_and_edited(self, parser) -> None:
        """Test that an ignored setting is written as any other, under its marked key."""
        config = parser.parse("[s]\n!!A=0\n")

        config["s"]["!!A"] = "2"
        config["s"]["!B"] = "3"

        assert str(config) == "[s]\n!!A=2\n!B=3\n"
        assert dict(parser.parse(str(config))) == dict(config)


class TestCommentsAndBlankLines:
    """``comment`` and ``blank_line``, and the comment and blank lines above a header."""

    @pytest.mark.parametrize(
        "source",
        [
            "# at the top\nA=1\n",
            "  # indented\nA=1\n",
            "[s]\nA=1\n    # indented, below a setting\n",
            "[s]\n# about A\nA=1\n",
            "A=1\n\n# about s\n# and more\n[s]\nB=2\n",
            "\n\nA=1\n\n",
            "# nothing but a comment\n",
            "",
        ],
    )
    def test_a_comment_or_a_blank_line_survives_untouched(self, parser, source) -> None:
        """Test every position a comment may take, and a file of nothing but a comment."""
        assert str(parser.parse(source)) == source


class TestRejected:
    """Input this format refuses, rather than reading as something else."""

    @pytest.mark.parametrize(
        "source",
        [
            "  A=1",
            "A",
            "=1",
            "a b=1",
            "[s",
            "[[s]]",
            "[s] x",
            "[s]\n  x=1",
            # Rose reads these four: the first takes it back to the settings of no section,
            # and the last is the setting "[a]".
            "[]",
            " [s]",
            "[ s ]",
            "[a]=1",
        ],
    )
    def test_malformed_input_raises(self, parser, source) -> None:
        """Test that each of these raises rather than parsing.

        A setting cannot be indented except as part of a value, nor follow a header on its
        line, and a header holds no bracket and no blank at either end.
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
            ("crlf line endings", "A=1\r\n[s]\r\nB=2\r\n  =3\r\n"),
            ("no trailing newline", "[s]\nA=1"),
            ("tab whitespace", "A\t=\t1\t\n"),
            ("trailing blank lines", "[s]\nA=1\n\n\n"),
            ("whitespace-only line", "A=1\n  \n[s]\n"),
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

    @pytest.mark.parametrize("source", ["A = 1\n", "A= 1\n", "A =1\n", "A=1\n", "A  =  1\n", "A =\n"])
    def test_whitespace_stays_on_its_own_side(self, parser, source) -> None:
        """Test that the position of a single whitespace run survives."""
        assert str(parser.parse(source)) == source


class TestEditingAValue:
    """Writing a value back into the file, changing that and nothing else."""

    @pytest.mark.parametrize("value", ["16", "'P1M'", ".true.", "18,16", "*=/scratch/tm70/model_scaling", "true"])
    def test_a_value_is_written_exactly_as_given(self, parser, value) -> None:
        """Test that the string is the text after the equals sign, quotes and all."""
        config = parser.parse("[s]\nA=1\nB=2\n")

        config["s"]["A"] = value

        assert str(config) == f"[s]\nA={value}\nB=2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_one_line_replaces_a_value_of_several(self, parser) -> None:
        """Test that the continuation lines go with the value they continued."""
        config = parser.parse("[s]\nA=one\n  =two\nB=2\n")

        config["s"]["A"] = "single"

        assert str(config) == "[s]\nA=single\nB=2\n"

    def test_a_value_of_several_lines_can_be_written_over_itself(self, parser) -> None:
        """Test that a token already holding a value keeps its text."""
        source = "[s]\nA=one\n  =two\n"
        config = parser.parse(source)

        config["s"]["A"] = "one\ntwo"

        assert str(config) == source

    @pytest.mark.parametrize("value", ["", " padded", "padded ", "two\nlines"])
    def test_what_is_not_one_line_of_text_is_refused(self, parser, value) -> None:
        """Test the strings the line after an equals sign cannot hold as they are.

        Rose trims a value, and new continuation lines would need an indent to copy.
        """
        config = parser.parse("[s]\nA=1\n")

        with pytest.raises(UnsupportedEntryError):
            config["s"]["A"] = value
        with pytest.raises(UnsupportedEntryError):
            config["s"]["B"] = value

        assert str(config) == "[s]\nA=1\n"

    @pytest.mark.parametrize("value", [16, True, 1.5, ["a", "b"]])
    def test_a_value_that_is_not_a_string_is_refused(self, parser, value) -> None:
        """Test that a number, a boolean or a list is refused, for Rose has no types."""
        config = parser.parse("[s]\nA=1\n")

        with pytest.raises(TypeError):
            config["s"]["A"] = value
        with pytest.raises(UnsupportedEntryError):
            config["s"]["B"] = value

        assert str(config) == "[s]\nA=1\n"

    def test_a_null_takes_a_value_and_a_value_does_not_become_a_null(self, parser) -> None:
        """Test that ``KEY=`` becomes ``KEY=2`` where it stands, and not the reverse.

        Deleting the key and assigning it again is how a value becomes a null.
        """
        config = parser.parse("[s]\nA=1\nB=\nC=3\n")

        with pytest.raises(TypeError):
            config["s"]["A"] = None
        config["s"]["B"] = "2"
        assert str(config) == "[s]\nA=1\nB=2\nC=3\n"


class TestAddingAnEntry:
    """Writing a key the file does not have, in the format's own syntax."""

    def test_a_new_setting_follows_the_last_of_its_section(self, parser) -> None:
        """Test that a setting joins its section, before the blank line parting the next."""
        config = parser.parse("[a]\nx=1\n\n[b]\ny=2\n")

        config["a"]["z"] = "3"

        assert str(config) == "[a]\nx=1\nz=3\n\n[b]\ny=2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_setting_follows_a_value_of_several_lines(self, parser) -> None:
        """Test that the continuation lines of the setting above are not split."""
        config = parser.parse("[s]\nA=one\n  =two\n")

        config["s"]["B"] = "3"

        assert str(config) == "[s]\nA=one\n  =two\nB=3\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_top_level_setting_goes_above_the_first_section(self, parser) -> None:
        """Test that a setting of no section is not written into the last section.

        Nothing closes a section, so a line after the last one would be read as part of it.
        """
        config = parser.parse("root-dir=*=/x\n\n[a]\nx=1\n")

        config["root-dir{share}"] = "*=/y"

        assert str(config) == "root-dir=*=/x\nroot-dir{share}=*=/y\n\n[a]\nx=1\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("source", "written"),
        [
            ("[a]\nx=1\n", "A=1\n[a]\nx=1\n"),
            ("# about the file\n\n[a]\nx=1\n", "# about the file\nA=1\n\n[a]\nx=1\n"),
            ("# about the file\n[a]\nx=1\n", "# about the file\nA=1\n[a]\nx=1\n"),
            ("\n# about a\n[a]\nx=1\n", "A=1\n\n# about a\n[a]\nx=1\n"),
        ],
        ids=["no comment", "a file comment", "a file comment above a header", "a comment heading a"],
    )
    def test_a_new_top_level_setting_where_the_file_has_none(self, parser, source, written) -> None:
        """Test that the first setting of no section goes first, below the file's comments.

        The comments opening the file are the file's, up to its first blank line, as Rose
        reads them, while a comment right above a header after that heads its section.
        """
        config = parser.parse(source)

        config["A"] = "1"

        assert str(config) == written
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_section_goes_last_parted_like_the_one_above(self, parser) -> None:
        """Test that a new section copies the blank line above the last one."""
        config = parser.parse("[a]\nx=1\n\n# about b\n[b]\ny=2\n")

        config["c"] = {"z": "3"}

        assert str(config) == "[a]\nx=1\n\n# about b\n[b]\ny=2\n\n[c]\nz=3\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_section_keeps_the_final_newline(self, parser) -> None:
        """Test a file with no final line break, whose new section ends it the same way."""
        config = parser.parse("[a]\nx=1\n\n[b]\ny=2")

        config["c"] = {"z": "3"}

        assert str(config) == "[a]\nx=1\n\n[b]\ny=2\n\n[c]\nz=3"

    def test_the_first_section_of_a_file(self, parser) -> None:
        """Test the declared template, a blank line and a header, with nothing to copy."""
        config = parser.parse("A=1\n")

        config["s"] = {"B": "2"}

        assert str(config) == "A=1\n\n[s]\nB=2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_the_first_section_of_an_empty_file(self, parser) -> None:
        """Test that the line ``parse`` adds stays below a new section, as the file's end.

        The template's blank line comes first, so the file starts with one.
        """
        config = parser.parse("")

        config["s"] = {"B": "2"}

        assert str(config) == "\n[s]\nB=2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    @pytest.mark.parametrize(
        ("source", "written"),
        [
            ("meta=x\n\n", "meta=x\n\n\n[s]\nB=2\n"),
            ("\n", "\n\n[s]\nB=2\n"),
            ("A=1\n\n# about the file\n", "A=1\n\n# about the file\n\n[s]\nB=2\n"),
            ("# about the file\n", "# about the file\n\n[s]\nB=2\n"),
        ],
        ids=["a blank line", "a single line break", "a comment", "only a comment"],
    )
    def test_a_new_section_goes_below_every_line_of_no_section(self, parser, source, written) -> None:
        """Test that a new section goes past the blank lines and comments of no section.

        Below a section they would be read as part of it, so its rule takes none there, and
        a section spliced in above them could not be written out.
        """
        config = parser.parse(source)

        config["s"] = {"B": "2"}

        assert str(config) == written
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_never_lands_between_a_comment_and_the_section_it_heads(self, parser) -> None:
        """Test that the comment above a header stays with it as the section above grows."""
        config = parser.parse("[a]\nx=1\n# about b\n[b]\ny=2\n")

        config["a"]["z"] = "3"

        assert str(config) == "[a]\nx=1\nz=3\n# about b\n[b]\ny=2\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_a_new_key_ends_its_line_like_its_neighbour(self, parser) -> None:
        """Test that a file with Windows line endings gets one on the new line too."""
        config = parser.parse("[s]\r\nA=1\r\n")

        config["s"]["B"] = "2"

        assert str(config) == "[s]\r\nA=1\r\nB=2\r\n"

    def test_a_null_setting(self, parser) -> None:
        """Test that ``None`` is written as a key and an equals sign."""
        config = parser.parse("[s]\nA=1\n")

        config["s"]["B"] = None

        assert str(config) == "[s]\nA=1\nB=\n"
        assert dict(parser.parse(str(config))) == dict(config)

    def test_what_a_rose_configuration_cannot_express(self, parser) -> None:
        """Test the additions the format has no syntax for.

        A section holds no section, and a new section is named as a key is: a name with a
        blank in it can be read and edited, but not added.
        """
        config = parser.parse("[s]\nA=1\n")

        with pytest.raises(UnsupportedEntryError):
            config["s"]["N"] = {"Y": "1"}
        with pytest.raises(ValueError, match="Not a valid configuration key"):
            config["a section"] = {"Y": "1"}
        with pytest.raises(ValueError, match="Not a valid configuration key"):
            config["s"]["a b"] = "1"

        assert str(config) == "[s]\nA=1\n"


class TestDeleting:
    """Removing an entry, and the line or lines it occupied."""

    def test_deleting_the_last_setting_leaves_the_section(self, parser) -> None:
        """Test that an empty section is still a section.

        ``block`` is a plain repetition, which pruning stops at.
        """
        config = parser.parse("[a]\nx=1\n\n[b]\ny=2\n")

        del config["a"]["x"]

        assert str(config) == "[a]\n\n[b]\ny=2\n"
        assert dict(parser.parse(str(config))) == {"a": {}, "b": {"y": "2"}}

    def test_a_section_goes_with_its_heading_comment(self, parser) -> None:
        """Test that the comment and the blank line above a header go with its section."""
        config = parser.parse("[a]\nx=1\n\n# about b\n[b]\ny=2\n\n[c]\nz=3\n")

        del config["b"]

        assert str(config) == "[a]\nx=1\n\n[c]\nz=3\n"

    def test_the_comments_opening_the_file_stay_when_the_first_section_goes(self, parser) -> None:
        """Test that the comments above the first header are the file's, as for Rose."""
        config = parser.parse("# Suite for X\n[jinja2:suite.rc]\nA=1\n[env]\nB=2\n")

        del config["jinja2:suite.rc"]

        assert str(config) == "# Suite for X\n[env]\nB=2\n"

    def test_deleting_the_last_section_keeps_the_final_newline(self, parser) -> None:
        """Test that the line break ending the file is not the last section's to take."""
        config = parser.parse("A=1\n\n[a]\nx=1\n")

        del config["a"]

        assert str(config) == "A=1\n"

    def test_every_entry_that_wrote_a_key_is_removed(self, parser) -> None:
        """Test that a key assigned twice does not reappear the next time it is read."""
        config = parser.parse("A=1\nA=2\nB=3\n")

        del config["A"]

        assert str(config) == "B=3\n"
        assert dict(parser.parse(str(config))) == dict(config)


# =============================================================================
# End to end
# =============================================================================

SAMPLE = """\
# A made-up suite configuration, in the shape of a Unified Model suite's.
root-dir=*=/scratch/tm70/x

[jinja2:suite.rc]
MAIN_ATM_PROCX=24
MAIN_ATM_PROCY=24
!!MAIN_IOS_NPROC=0
MAIN_CLOCK='PT1H10M'
SITES='nci',
     ='other'

# The model's own sizes.
[namelist:nlsizes]
global_row_length=192
global_rows=144

[!namelist:ignored]
x=1
"""

SAMPLE_VALUES = {
    "root-dir": "*=/scratch/tm70/x",
    "jinja2:suite.rc": {
        "MAIN_ATM_PROCX": "24",
        "MAIN_ATM_PROCY": "24",
        "!!MAIN_IOS_NPROC": "0",
        "MAIN_CLOCK": "'PT1H10M'",
        "SITES": "'nci',\n'other'",
    },
    "namelist:nlsizes": {"global_row_length": "192", "global_rows": "144"},
    "!namelist:ignored": {"x": "1"},
}

SAMPLE_EDITED = """\
# A made-up suite configuration, in the shape of a Unified Model suite's.
root-dir=*=/scratch/tm70/model_scaling
root-dir{share}=*=/scratch/tm70/share

[jinja2:suite.rc]
MAIN_ATM_PROCX=16
MAIN_ATM_PROCY=24
!!MAIN_IOS_NPROC=0
MAIN_CLOCK='P1M'
SITES='nci',
     ='other'
rg01_rs01_m01_nproc=18,16

# The model's own sizes.
[namelist:nlsizes]
global_row_length=192
global_rows=144
l_new=.true.

[!namelist:ignored]
x=1

[namelist:new]
a=true
"""


def test_a_whole_file_parses_edits_and_round_trips(parser) -> None:
    """Test that the rules above compose, over a file carrying all of them at once.

    It pins what no focused test can: where each new entry lands, and that editing one
    entry leaves every other line alone.
    """
    config = parser.parse(SAMPLE)
    assert dict(config) == SAMPLE_VALUES
    assert str(config) == SAMPLE

    config["root-dir"] = "*=/scratch/tm70/model_scaling"
    config["jinja2:suite.rc"]["MAIN_ATM_PROCX"] = "16"
    config["jinja2:suite.rc"]["MAIN_CLOCK"] = "'P1M'"

    config["root-dir{share}"] = "*=/scratch/tm70/share"
    config["jinja2:suite.rc"]["rg01_rs01_m01_nproc"] = "18,16"
    config["namelist:nlsizes"]["l_new"] = ".true."
    config["namelist:new"] = {"a": "true"}

    assert str(config) == SAMPLE_EDITED
    assert dict(parser.parse(str(config))) == dict(config)


@pytest.mark.parametrize(("container", "category", "expected"), canonical_rows("rose_conf"))
def test_canonical_entry_text(parser, container, category, expected) -> None:
    """Test the text this format writes for a new entry with no neighbour to copy from.

    Byte-exact, and re-parsed in the container it was written for.
    """
    assert_canonical_entry(parser, container, category, expected, TEXT_VALUES)


# =============================================================================
# The settings and sections Rose uses, and the ones it ignores
# =============================================================================

SUITE = """\
[jinja2:suite.rc]
MAIN_ATM_PROCX=24
!!MAIN_IOS_NPROC=0
!USER_SET=1
EMPTY=

# The sizes are not read.
[!namelist:nlsizes]
global_row_length=192
"""


class TestActive:
    """What Rose uses of a configuration, under names without marks."""

    def test_the_parser_returns_a_rose_configuration_for_the_file_and_each_section(self, parser) -> None:
        config = parser.parse(SUITE)

        assert type(config) is RoseConfig
        assert type(config["jinja2:suite.rc"]) is RoseConfig

    def test_ignored_settings_and_sections_are_left_out(self, parser) -> None:
        config = parser.parse(SUITE)

        assert list(config.active()) == ["jinja2:suite.rc"]
        assert config["jinja2:suite.rc"].active() == {"MAIN_ATM_PROCX": "24", "EMPTY": None}

    def test_a_section_in_use_is_the_section_itself(self, parser) -> None:
        """Test that a change made through what ``active`` returns is made to the file."""
        config = parser.parse(SUITE)

        config.active()["jinja2:suite.rc"]["MAIN_ATM_PROCX"] = "16"

        assert "MAIN_ATM_PROCX=16\n" in str(config)

    @pytest.mark.parametrize(
        ("text", "active"),
        [("A=1\n!A=2\n", {}), ("!A=2\nA=1\n", {"A": "1"}), ("A=1\n!A=2\nA=3\n", {"A": "3"})],
        ids=["ignored-last", "used-last", "used-ignored-used"],
    )
    def test_a_name_in_both_states_is_in_the_state_written_last(self, parser, text, active) -> None:
        """Test that the file is read as Rose reads it: a later line replaces an earlier."""
        assert parser.parse(text).active() == active

    @pytest.mark.parametrize(
        ("text", "active"),
        [
            ("[!s]\nA=1\n\n[s]\nB=2\n", {"s": {"A": "1", "B": "2"}}),
            ("[s]\nA=1\n\n[!s]\nB=2\n\n[s]\nC=3\n", {"s": {"A": "1", "B": "2", "C": "3"}}),
            ("[s]\nA=1\n\n[!s]\nB=2\n", {}),
        ],
        ids=["ignored-used", "used-ignored-used", "used-ignored"],
    )
    def test_a_section_in_both_states_holds_the_settings_of_all_its_blocks(self, parser, text, active) -> None:
        """Test that the settings under an ignored header count once a later one is in use.

        Rose's ``ConfigLoader.load`` keys a section by its name without marks, so a header
        written again gives the one section its state and goes on adding to it.
        """
        config = parser.parse(text)

        assert {name: section.active() for name, section in config.active().items()} == active
        assert str(config) == text

    @pytest.mark.parametrize(
        ("text", "active"),
        [
            ("[s]\nA=1\nB=1\n\n[!s]\nA=2\n!B=2\n\n[s]\nC=3\n", {"A": "2", "C": "3"}),
            ("[!s]\n!A=1\n\n[s]\nA=2\n", {"A": "2"}),
            ("[!s]\nA=1\n\n[s]\nA=2\n\n[!s]\nA=3\n\n[s]\nB=4\n", {"A": "3", "B": "4"}),
        ],
        ids=["ignored-later", "used-later", "interleaved"],
    )
    def test_a_setting_in_several_blocks_is_as_it_is_written_last(self, parser, text, active) -> None:
        """Test that the order of the file decides, not the order of the sections' keys.

        Each of ``s`` and ``!s`` merges its own blocks, so either read after the other would
        give ``A`` the value of a block that is not the last to write it.
        """
        config = parser.parse(text)

        assert config["s"].active() == active
        assert config["!s"].active() == active

    def test_a_section_in_both_states_is_returned_as_the_section_in_use(self, parser) -> None:
        """Test that a new setting given through what ``active`` returns goes under it."""
        config = parser.parse("[!s]\nA=1\n\n[s]\nB=2\n")

        assert config.active()["s"] is config["s"]
        config.active()["s"].enable("C", "6")

        assert str(config) == "[!s]\nA=1\n\n[s]\nB=2\nC=6\n"
        assert config["s"].active() == {"A": "1", "B": "2", "C": "6"}

    def test_an_assignment_changes_a_setting_where_its_own_section_writes_it(self, parser) -> None:
        """Test that a later block of the other state still wins over an assigned value.

        As Rose reads it. ``enable`` is what writes a value where Rose reads it.
        """
        config = parser.parse("[s]\nA=1\n\n[!s]\nA=9\n\n[s]\nB=2\n")

        config.active()["s"]["A"] = "5"

        assert str(config) == "[s]\nA=5\n\n[!s]\nA=9\n\n[s]\nB=2\n"
        assert config["s"].active() == {"A": "9", "B": "2"}

    def test_a_section_deleted_reads_only_its_own_blocks(self, parser) -> None:
        """Test that a section held after its deletion reads none of the other blocks."""
        config = parser.parse("[s]\nA=1\n[!s]\nB=2\n[!!s]\nC=3\n")
        held = config["!s"]

        del config["!s"]

        assert held.active() == {"B": "2"}

    def test_a_setting_of_the_name_of_a_section_is_not_read_with_it(self, parser) -> None:
        """Test that only sections are read as blocks of a section's name."""
        config = parser.parse("!s=1\n\n[s]\nA=1\n")

        with patch.object(ConfigStore, "merged_child") as merged_child:
            assert config["s"].active() == {"A": "1"}
        merged_child.assert_not_called()


class TestEnable:
    """Making a setting or a section one that Rose uses."""

    @pytest.mark.parametrize(
        ("text", "key", "value", "error"),
        [
            ("!a=1\nb=2\n", "a", "", UnsupportedEntryError),
            ("a=0\n!a=1\nb=2\n", "a", "two\nlines", UnsupportedEntryError),
            ("[!s]\nx=1\n", "s", "5", TypeError),
        ],
        ids=["empty-value", "several-states", "section"],
    )
    def test_a_value_that_cannot_be_written_changes_nothing(self, parser, text, key, value, error) -> None:
        """Test that the marks stay when the value is refused.

        The value used to be written after the marks were removed, so the setting was left
        enabled with the value it was meant to lose.
        """
        config = parser.parse(text)

        with pytest.raises(error):
            config.enable(key, value)

        assert str(config) == text

    def test_an_ignored_setting_loses_its_marks_where_it_stands(self, parser) -> None:
        config = parser.parse(SUITE)

        config["jinja2:suite.rc"].enable("MAIN_IOS_NPROC")

        assert str(config) == SUITE.replace("!!MAIN_IOS_NPROC=0", "MAIN_IOS_NPROC=0")
        assert config["jinja2:suite.rc"].active()["MAIN_IOS_NPROC"] == "0"

    @pytest.mark.parametrize("key", ["MAIN_IOS_NPROC", "!!MAIN_IOS_NPROC", "!MAIN_IOS_NPROC"])
    def test_a_value_is_written_with_it_however_the_name_is_given(self, parser, key) -> None:
        config = parser.parse(SUITE)

        config["jinja2:suite.rc"].enable(key, "4")

        assert str(config) == SUITE.replace("!!MAIN_IOS_NPROC=0", "MAIN_IOS_NPROC=4")

    def test_a_setting_already_in_use_only_takes_the_value(self, parser) -> None:
        config = parser.parse(SUITE)

        config["jinja2:suite.rc"].enable("MAIN_ATM_PROCX")
        assert str(config) == SUITE
        config["jinja2:suite.rc"].enable("MAIN_ATM_PROCX", "16")
        assert str(config) == SUITE.replace("PROCX=24", "PROCX=16")

    def test_a_setting_without_a_value_is_given_one(self, parser) -> None:
        config = parser.parse(SUITE)

        config["jinja2:suite.rc"].enable("EMPTY", "x")

        assert str(config) == SUITE.replace("EMPTY=", "EMPTY=x")

    def test_a_setting_the_section_does_not_have_is_added_with_its_value(self, parser) -> None:
        config = parser.parse(SUITE)

        config["jinja2:suite.rc"].enable("NEW", "1")

        assert str(config) == SUITE.replace("EMPTY=\n", "EMPTY=\nNEW=1\n")

    def test_a_setting_the_section_does_not_have_and_no_value(self, parser) -> None:
        config = parser.parse(SUITE)

        with pytest.raises(KeyError, match="NEW"):
            config["jinja2:suite.rc"].enable("NEW")
        assert str(config) == SUITE

    def test_an_ignored_section_keeps_its_settings_and_its_comment(self, parser) -> None:
        config = parser.parse(SUITE)

        config.enable("namelist:nlsizes")

        assert str(config) == SUITE.replace("[!namelist:nlsizes]", "[namelist:nlsizes]")
        assert config.active()["namelist:nlsizes"] == {"global_row_length": "192"}

    def test_a_name_in_both_states_is_left_written_once_where_it_was_last(self, parser) -> None:
        """Test that the lines Rose reads over go, so the file says what Rose reads."""
        config = parser.parse("A=1\nB=0\n!A=2\n")

        config.enable("A")

        assert str(config) == "B=0\nA=2\n"

    def test_a_setting_written_twice_in_the_state_to_change(self, parser) -> None:
        """Test that every line of a setting written more than once loses its marks."""
        config = parser.parse("!A=1\n!A=2\n")

        config.enable("A", "3")

        assert str(config) == "A=1\nA=3\n"

    @pytest.mark.parametrize(
        ("text", "section", "written"),
        [
            ("[s]\nA=2\n\n[!s]\n!A=1\n\n[s]\nB=3\n", "s", "[s]\n\n[!s]\nA=7\n\n[s]\nB=3\n"),
            ("[s]\nA=2\n\n[!s]\n!A=1\n\n[s]\nB=3\n", "!s", "[s]\n\n[!s]\nA=7\n\n[s]\nB=3\n"),
            ("[s]\nA=1\n\n[!s]\nA=2\n\n[s]\nA=3\n", "!s", "[s]\nA=1\n\n[!s]\n\n[s]\nA=7\n"),
            ("[!s]\nA=1\n\n[s]\nB=3\n", "s", "[!s]\nA=7\n\n[s]\nB=3\n"),
        ],
        ids=["in-another-section", "in-this-section", "in-another-block-of-this-key", "only-in-another-section"],
    )
    def test_a_section_in_both_states_is_changed_where_rose_reads_the_setting(
        self, parser, text, section, written
    ) -> None:
        """Test that the setting is changed in the block that writes it last, of any state.

        The lines Rose reads over go from every block of the name, so ``active`` reads the
        value given.
        """
        config = parser.parse(text)

        config[section].enable("A", "7")

        assert str(config) == written
        assert config["s"].active()["A"] == "7"


class TestIgnore:
    """Making a setting or a section one that Rose ignores."""

    @pytest.mark.parametrize(("mark", "written"), [("!", "!MAIN_ATM_PROCX=24"), ("!!", "!!MAIN_ATM_PROCX=24")])
    def test_a_setting_takes_the_mark_where_it_stands(self, parser, mark, written) -> None:
        config = parser.parse(SUITE)

        config["jinja2:suite.rc"].ignore("MAIN_ATM_PROCX", mark)

        assert str(config) == SUITE.replace("MAIN_ATM_PROCX=24", written)
        assert "MAIN_ATM_PROCX" not in config["jinja2:suite.rc"].active()

    def test_the_default_mark_is_the_one_of_a_user(self, parser) -> None:
        config = parser.parse(SUITE)

        config.ignore("jinja2:suite.rc")

        assert str(config).startswith("[!jinja2:suite.rc]\n")
        assert config.active() == {}

    def test_an_ignored_setting_changes_its_mark(self, parser) -> None:
        config = parser.parse(SUITE)

        config["jinja2:suite.rc"].ignore("MAIN_IOS_NPROC", "!")

        assert str(config) == SUITE.replace("!!MAIN_IOS_NPROC", "!MAIN_IOS_NPROC")

    def test_a_setting_the_section_does_not_have(self, parser) -> None:
        with pytest.raises(KeyError, match="NEW"):
            parser.parse(SUITE)["jinja2:suite.rc"].ignore("NEW")

    def test_a_mark_rose_does_not_have(self, parser) -> None:
        config = parser.parse(SUITE)

        with pytest.raises(ValueError, match="'!' or '!!'"):
            config.ignore("jinja2:suite.rc", "#")
        assert str(config) == SUITE

    @pytest.mark.parametrize(
        ("text", "written"),
        [
            ("[s]\n!A=2\n\n[!s]\nA=1\n\n[s]\nB=3\n", "[s]\n\n[!s]\n!A=1\n\n[s]\nB=3\n"),
            ("[!s]\nA=1\nB=2\n\n[s]\nC=3\n", "[!s]\n!A=1\nB=2\n\n[s]\nC=3\n"),
        ],
        ids=["in-another-section", "only-in-another-section"],
    )
    def test_a_section_in_both_states_is_changed_where_rose_reads_the_setting(self, parser, text, written) -> None:
        """Test that a setting ``active`` lists is ignored in the block writing it last."""
        config = parser.parse(text)

        config.active()["s"].ignore("A")

        assert str(config) == written
        assert "A" not in config["s"].active()

    def test_a_section_written_in_more_than_one_state_is_refused(self, parser) -> None:
        """Test that the settings of a section are not deleted to settle its state."""
        text = "[s]\na=1\n\n[!s]\nb=2\n"
        config = parser.parse(text)

        with pytest.raises(ValueError, match="more than one state"):
            config.ignore("s")
        with pytest.raises(ValueError, match="more than one state"):
            config.enable("s")
        assert str(config) == text
