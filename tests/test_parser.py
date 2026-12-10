# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``ConfigParser`` base class, and the integration suite behind it.

This is the one test module that does **not** isolate its subject. Every other parser module
is exercised through fakes standing in for its neighbours; here the whole stack runs for
real, driven the way a caller drives it -- ``parse()``, then the mapping interface -- since
that is what ``ConfigParser`` is the entry point to, and because round-trip fidelity is a
property of the stack rather than of any module in it. Together with the four format modules
these are the tests that would catch a break the isolated ones cannot see.

Nearly everything runs against ``TOY_GRAMMAR``, which is unlike any real format on purpose:
it admits every value type at once and every entry category, so one grammar reaches paths
that would otherwise need three. What it cannot write is a block named by a chain of keys,
which ``HeaderParser`` adds.
"""

import copy
import pickle
from pathlib import Path

import pytest
from conftest import CANONICAL, CHAIN_CANONICAL, PARSERS, TOY_GRAMMAR, Parser, run_in_ascii_locale
from lark.exceptions import UnexpectedInput

from access.config.config_dict import Config
from access.config.grammar_values import UnsupportedEntryError
from access.config.parser import ConfigParser


def test_parser_is_abstract() -> None:
    """Test that the base class cannot be instantiated without a grammar.

    A subclass without the abstract grammar fails at construction, not inside ``parse``.
    """
    with pytest.raises(TypeError):
        ConfigParser()

    class NoGrammar(ConfigParser):
        @property
        def key_case(self) -> str:
            return "upper"

    with pytest.raises(TypeError):
        NoGrammar()


def test_parser_declares_defaults() -> None:
    """Test the properties a format only overrides when it has to.

    A subclass supplying only a grammar has case-sensitive keys and declares no template.
    """

    class Minimal(ConfigParser):
        @property
        def grammar(self) -> str:
            return TOY_GRAMMAR

    parser = Minimal()

    assert parser.entry_templates == {}
    assert parser.key_case == "keep"
    assert parser.repeated_keys == "last"
    assert parser.null_values == "replace"
    assert parser.algorithm == "earley"
    assert parser.config_class is Config
    assert type(parser.parse("a=1")) is Config

    # Whatever the subclass declares is what reaches the parsed configuration.
    ctx = parser.parse("a=1")._store.ctx
    assert ctx.entry_templates == {}
    assert ctx.key_case == "keep"
    assert ctx.repeated_keys == "last"
    assert ctx.null_values == "replace"
    assert ctx.type_changes == "refuse"
    assert ctx.lark.options.parser == "earley"


def test_a_parser_may_have_its_grammar_compiled_for_lalr() -> None:
    """Test that the algorithm a format declares is the one its file is read with."""

    class OnePass(ConfigParser):
        @property
        def algorithm(self) -> str:
            return "lalr"

        @property
        def grammar(self) -> str:
            return 'start: line*\nline: key "=" integer NEWLINE -> key_value\n%import config (key, integer, NEWLINE)'

    config = OnePass().parse("a=1\nb=2")

    assert config._store.ctx.lark.options.parser == "lalr"
    assert dict(config) == {"a": 1, "b": 2}
    assert str(config) == "a=1\nb=2"


def test_a_parser_reading_the_first_entry_of_a_key_edits_that_entry() -> None:
    """Test that the ``repeated_keys`` a format declares is the one its file is read with.

    Read as the last, ``a=1,2,3 a=4`` is ``[4, 2, 3]``. Deleting the key deletes both.
    """

    class First(Parser):
        @property
        def repeated_keys(self) -> str:
            return "first"

    config = First().parse("a=1,2,3 a=4 b=0")

    assert config._store.ctx.repeated_keys == "first"
    assert config["a"] == [1, 2, 3]
    config["a"][0] = 5
    assert str(config) == "a=5,2,3 a=4 b=0"
    del config["a"]
    assert str(config) == "b=0"


def test_a_repeated_blocks_policy_that_does_not_exist() -> None:
    """Test that a misspelt policy raises, rather than reading as ``"merge"``."""

    class Misspelt(Parser):
        @property
        def repeated_blocks(self) -> str:
            return "Separate"

    with pytest.raises(ValueError, match="repeated_blocks must be 'merge' or 'separate', not 'Separate'"):
        Misspelt().parse("a=1")


def test_a_repeated_keys_policy_that_does_not_exist() -> None:
    """Test that a misspelt policy raises, rather than reading as ``"last"``."""

    class Misspelt(Parser):
        @property
        def repeated_keys(self) -> str:
            return "First"

    with pytest.raises(ValueError, match="repeated_keys must be 'last' or 'first', not 'First'"):
        Misspelt().parse("a=1 a=2")


@pytest.mark.parametrize("earlier", ["1", "1,2,3"])
def test_a_valueless_entry_replaces_a_value_by_default(parser, earlier: str) -> None:
    """Test that the later entry wins, a scalar's or a list's, where nulls do not keep."""
    config = parser.parse(f"a={earlier} a=")

    assert config["a"] is None


def test_a_parser_whose_nulls_keep_a_value_reads_the_earlier_one() -> None:
    """Test that the ``null_values`` a format declares is the one its file is read with."""

    class Keeping(Parser):
        @property
        def null_values(self) -> str:
            return "keep"

    config = Keeping().parse("a=1 a=")

    assert config._store.ctx.null_values == "keep"
    assert config["a"] == 1


def test_a_null_values_policy_that_does_not_exist() -> None:
    """Test that a misspelt policy raises, rather than reading as ``"replace"``."""

    class Misspelt(Parser):
        @property
        def null_values(self) -> str:
            return "Keep"

    with pytest.raises(ValueError, match="null_values must be 'replace' or 'keep', not 'Keep'"):
        Misspelt().parse("a=1 a=")


def test_a_parser_refuses_a_value_of_another_type_by_default(parser) -> None:
    """Test that, unless the parser was made to take one, a change of type raises."""
    config = parser.parse("a=1 b=2,3")

    with pytest.raises(TypeError, match="change the type"):
        config["a"] = [1, 2]

    assert str(config) == "a=1 b=2,3"


@pytest.mark.parametrize("type_changes", ["shape", "any"])
def test_a_parser_made_to_take_a_list_for_a_scalar(type_changes: str) -> None:
    """Test that the entry is rewritten where it stands, and read back as the list."""
    config = Parser(type_changes=type_changes).parse("a=1 b=2,3")

    config["a"] = [1, 2]
    config["b"] = 4

    assert str(config) == "a=1,2 b=4"
    assert dict(Parser().parse(str(config))) == dict(config) == {"a": [1, 2], "b": 4}


def test_a_parser_made_to_take_any_type(parser) -> None:
    """Test ``"any"`` against ``"shape"``, which keeps the type of the values."""
    shaped, taking = Parser(type_changes="shape").parse("a=1"), Parser(type_changes="any").parse("a=1")

    with pytest.raises(TypeError):
        shaped["a"] = ["x", "y"]
    taking["a"] = ["x", "y"]

    assert str(taking) == 'a="x","y"'


def test_a_subclass_that_does_not_call_the_constructor_refuses_type_changes() -> None:
    """Test a parser of a caller's own, made before ``ConfigParser`` had a constructor."""

    class Own(Parser):
        def __init__(self, verbose: bool = False) -> None:
            self.verbose = verbose

    config = Own().parse("a=1")

    assert config._store.ctx.type_changes == "refuse"
    with pytest.raises(TypeError):
        config["a"] = [1, 2]


def test_a_type_changes_policy_that_does_not_exist() -> None:
    with pytest.raises(ValueError, match="type_changes must be 'refuse', 'shape' or 'any', not 'sometimes'"):
        Parser(type_changes="sometimes")


def test_parser_returns_the_class_it_declares() -> None:
    """Test that a format's own configuration class is what ``parse`` returns."""

    class Special(Config):
        pass

    class SpecialParser(ConfigParser):
        @property
        def grammar(self) -> str:
            return TOY_GRAMMAR

        @property
        def config_class(self) -> type[Config]:
            return Special

    assert type(SpecialParser().parse("a=1")) is Special


@pytest.mark.parametrize("name", PARSERS)
def test_a_shipped_parser_declares_a_template_for_every_entry_it_can_write(name) -> None:
    """Test that the templates a shipped parser declares are those pinned in ``CANONICAL``.

    Nothing derives a missing template, so the declared and the pinned tables must agree.
    """
    declared = set(PARSERS[name]().entry_templates)
    pinned = {(container, category) for (grammar, container, category) in CANONICAL if grammar == name}
    pinned |= {(container, category) for (grammar, container, category, _) in CHAIN_CANONICAL if grammar == name}

    assert declared == pinned


def test_parser_appends_a_trailing_newline(parser) -> None:
    """Test that a file with no final newline parses just like one that has it.

    ``parse`` appends a newline and ``__str__`` strips one; formats pin the round trip.
    """
    without, with_newline = parser.parse("a=1"), parser.parse("a=1\n")

    assert dict(without) == dict(with_newline) == {"a": 1}
    assert str(without) == str(with_newline) == "a=1"


@pytest.mark.parametrize("end", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("as_path", [str, Path], ids=["str", "path"])
def test_load_and_save_keep_a_file_byte_for_byte(tmp_path: Path, end: str, as_path: type) -> None:
    """Test that a file loaded, edited and saved differs only where it was edited.

    Line endings are not translated on the way in or out, which reading and writing in text
    mode would do. A shipped grammar is used, since the toy one does not keep line breaks.
    """
    text = f"A = 1 ! one{end}B = 2{end}"
    source, target = tmp_path / "MOM_input", tmp_path / "MOM_override"
    source.write_bytes(text.encode())

    config = PARSERS["mom6_input"]().load(as_path(source))
    config.save(as_path(target))
    assert target.read_bytes() == text.encode()

    config["B"] = 3
    config.save(as_path(target))
    assert target.read_bytes() == text.replace("B = 2", "B = 3").encode()


def test_load_a_missing_file(parser, tmp_path: Path) -> None:
    """Test that a file that is not there raises as opening it does."""
    with pytest.raises(FileNotFoundError):
        parser.load(tmp_path / "missing.cfg")


def test_load_names_the_file_it_cannot_parse(parser, tmp_path: Path) -> None:
    """Test that the parser's own error is raised, with a note naming the file.

    Lark says where in the text it stopped, but not which file the text came from.
    """
    source = tmp_path / "broken.cfg"
    source.write_text("=1\n")

    with pytest.raises(UnexpectedInput) as raised:
        parser.load(source)

    assert raised.value.__notes__ == [f"while reading {source}"]


def test_config_type_logical(parser):
    """Test transformation and sanity checks of logical values"""
    config = parser.parse("a=.True. b=.FALSE.")
    assert config["a"]
    assert not config["b"]

    config["a"] = False
    assert str(config) == "a=.false.b=.FALSE."

    with pytest.raises(TypeError):
        config["a"] = "z"


def test_config_type_bool(parser):
    """Test transformation and sanity checks of bool values"""
    config = parser.parse("a=True b=False")
    assert config["a"]
    assert not config["b"]

    config["a"] = False
    assert str(config) == "a=False b=False"

    with pytest.raises(TypeError):
        config["a"] = "z"


def test_config_type_integer(parser):
    """Test transformation and sanity checks of integer values"""
    config = parser.parse("a=1 b=-2")
    assert config["a"] == 1
    assert config["b"] == -2

    config["a"] = 2
    assert str(config) == "a=2 b=-2"

    with pytest.raises(TypeError):
        config["a"] = "z"


def test_config_type_float(parser):
    """Test transformation and sanity checks of float values"""
    config = parser.parse("a=1.0e-2 b=-2.0E2 c=10.0")
    assert config["a"] == 1.0e-2
    assert config["b"] == -2.0e2
    assert config["c"] == 10.0

    config["a"] = 10.0e20
    config["b"] = 2e-10
    config["c"] = -20.0
    assert str(config) == "a=1.0e21 b=2.0E-10 c=-20.0"

    with pytest.raises(TypeError):
        config["a"] = "z"


def test_config_type_double(parser):
    """Test transformation and sanity checks of Fortran double values"""
    config = parser.parse("a=1.0d-2 b=-2.0D2")
    assert config["a"] == 1.0e-2
    assert config["b"] == -2.0e2

    config["a"] = 10.0e20
    config["b"] = -4.0e-20
    assert str(config) == "a=1.0d21 b=-4.0D-20"

    with pytest.raises(TypeError):
        config["a"] = "z"


def test_config_type_complex(parser):
    """Test transformation and sanity checks of complex values"""
    config = parser.parse("a=(1.0e-2, -2.0) b=(1.0, -2.0E2)")
    assert config["a"] == 1.0e-2 - 2.0j
    assert config["b"] == 1.0 - 2.0e2j

    config["a"] = 1.0e20 + 1.0j
    config["b"] = -2.0 + 1.0e-20j
    assert (str(config)) == "a=(1.0e20, 1.0)b=(-2.0, 1.0E-20)"

    with pytest.raises(TypeError):
        config["a"] = "z"


def test_config_type_double_complex(parser):
    """Test transformation and sanity checks of Fortran double complex values"""
    config = parser.parse("a = (1.0d-2, -2.0) b = (1.0, -2.0D2)")
    assert config["a"] == 1.0e-2 - 2.0j
    assert config["b"] == 1.0 - 2.0e2j

    config["a"] = 1.0e20 + 1.0j
    config["b"] = -2.0 + 1.0e-20j
    assert (str(config)) == "a=(1.0d20, 1.0)b=(-2.0, 1.0D-20)"

    with pytest.raises(TypeError):
        config["a"] = "z"


def test_config_type_identifier(parser):
    """Test transformation and sanity checks of identifier-like values"""
    config = parser.parse("a=Word b=a2_b1")
    assert config["a"] == "Word"
    assert config["b"] == "a2_b1"

    config["a"] = "new_word"
    assert str(config) == "a=new_word b=a2_b1"

    with pytest.raises(TypeError):
        config["a"] = 1

    with pytest.raises(TypeError):
        config["a"] = "a string"

    with pytest.raises(TypeError):
        config["a"] = "1"


def test_config_type_string(parser):
    """Test transformation and sanity checks of string values"""

    # Double-quoted strings
    config = parser.parse("a='string'b='another string'")
    assert config["a"] == "string"
    assert config["b"] == "another string"

    config["a"] = "new string"
    assert str(config) == "a='new string'b='another string'"

    # Single-quoted strings
    config = parser.parse('a="string" b="another string"')
    assert config["a"] == "string"
    assert config["b"] == "another string"

    config["a"] = "new string"
    assert str(config) == 'a="new string"b="another string"'

    # Sanity check
    with pytest.raises(TypeError):
        config["a"] = 1


def test_config_type_path(parser):
    """Test transformation and sanity checks of path-like values"""
    config = parser.parse("a=./file.txt b=/dir/subdir c=./")
    assert config["a"] == Path("./file.txt")
    assert config["b"] == Path("/dir/subdir")
    assert config["c"] == Path("./")

    config["a"] = Path("/another/path/file.bak")
    assert str(config) == "a=/another/path/file.bak b=/dir/subdir c=./"

    with pytest.raises(TypeError):
        config["a"] = 1


def test_config_type_null(parser):
    """Test transformation and sanity checks of null values"""
    config = parser.parse("a= b=")
    assert config["a"] is None
    assert config["b"] is None
    assert str(config) == "a=b="

    config["b"] = None
    assert str(config) == "a=b="

    # A value is written into the entry, where it stands.
    config["a"] = 1
    assert config["a"] == 1
    assert str(config) == "a=1 b="
    assert dict(parser.parse(str(config))) == {"a": 1, "b": None}


def test_config_list(parser):
    """Test transformation and sanity checks for lists"""
    config = parser.parse("a = 1, 2, 3 b=4,5,6")

    assert config["a"] == [1, 2, 3]
    assert config["b"] == [4, 5, 6]

    # List reconstruction
    assert str(config) == "a=1,2,3 b=4,5,6"

    # Update a single element by index
    config["a"][1] = 20
    assert config["a"] == [1, 20, 3]
    assert str(config) == "a=1,20,3 b=4,5,6"

    # Update using negative index
    config["b"][-1] = 60
    assert config["b"] == [4, 5, 60]
    assert str(config) == "a=1,20,3 b=4,5,60"

    # Replace list with new list of same length and type
    config["a"] = [10, 11, 12]
    assert config["a"] == [10, 11, 12]
    assert str(config) == "a=10,11,12 b=4,5,60"

    # After whole-list replacement, element updates still work
    config["a"][1] = 80
    assert config["a"] == [10, 80, 12]
    assert str(config) == "a=10,80,12 b=4,5,60"

    # Type mismatch when updating a single element
    with pytest.raises(TypeError):
        config["a"][0] = "string"

    # Slice assignment
    config["a"] = [10, 11, 12]
    config["a"][0:2] = [1, 2]
    assert config["a"] == [1, 2, 12]
    assert str(config) == "a=1,2,12 b=4,5,60"

    # Slice assignment with step
    config["a"] = [10, 20, 30]
    config["a"][::2] = [100, 300]
    assert config["a"] == [100, 20, 300]
    assert str(config) == "a=100,20,300 b=4,5,60"

    # Slice assignment of another length grows or shrinks the list
    config["a"][0:2] = [1]
    assert config["a"] == [1, 300]
    assert str(config) == "a=1,300 b=4,5,60"

    # Slice assignment with wrong type
    with pytest.raises(TypeError):
        config["a"][0:1] = ["string"]

    # Assigning scalar to list
    with pytest.raises(TypeError):
        config["a"] = 1

    # Change type of list item
    with pytest.raises(TypeError):
        config["a"] = ["A", 11, 12]

    # Changing list length
    config["a"] = [10, 11]
    assert str(config) == "a=10,11 b=4,5,60"
    config["a"] = [10, 11, 12, 13]
    assert str(config) == "a=10,11,12,13 b=4,5,60"
    assert dict(parser.parse(str(config))) == dict(config)

    # A list keeps at least two elements
    with pytest.raises(ValueError, match="at least two elements"):
        config["a"] = [10]
    assert str(config) == "a=10,11,12,13 b=4,5,60"

    # Assigning list to scalar
    with pytest.raises(TypeError):
        config = parser.parse("a = 1")
        config["a"] = [1, 2]


def test_config_list_element_update_in_block(parser):
    """Test updating individual elements in a list inside a block"""
    config = parser.parse("block < a:2 b:4|5|6 >")

    config["block"]["b"][1] = 50
    assert config["block"]["b"] == [4, 50, 6]
    assert str(config["block"]) == "a:2 b:4|50|6"


def test_config_block(parser):
    """Test transformation and sanity checks of blocks"""
    config = parser.parse("block < a:2 b:4|5|6 >")

    assert config["block"]["a"] == 2
    assert config["block"]["b"] == [4, 5, 6]
    assert dict(config["block"]) == {"a": 2, "b": [4, 5, 6]}

    # Block content reconstruction
    assert str(config) == "block<a:2 b:4|5|6>"
    assert str(config["block"]) == "a:2 b:4|5|6"

    # Block modification
    config["block"]["b"] = [4, 10, 6]
    assert config["block"]["b"] == [4, 10, 6]
    assert str(config["block"]) == "a:2 b:4|10|6"

    # Directly updating an entire block is not allowed
    with pytest.raises(SyntaxError):
        config["block"] = {"a": 4, "b": [10, 11, 12]}


def test_config_del(parser):
    """Test for deleting items from config"""

    # Delete key-value
    config = parser.parse("c=1 block < a:2 b:4|5|6 >")
    del config["c"]
    assert dict(config) == {"block": {"a": 2, "b": [4, 5, 6]}}
    assert str(config) == "block<a:2 b:4|5|6>"

    # Delete key-value inside block
    config = parser.parse("c=1 block < a:2 b:4|5|6 >")
    del config["block"]["a"]
    assert dict(config) == {"c": 1, "block": {"b": [4, 5, 6]}}
    assert str(config) == "c=1 block<b:4|5|6>"

    # Delete block
    config = parser.parse("c=1 block < a:2 b:4|5|6 >")
    del config["block"]
    assert dict(config) == {"c": 1}
    assert str(config) == "c=1"

    # Delete everything
    config = parser.parse("c=1 block < a:2 b:4|5|6 >")
    del config["block"]
    del config["c"]
    assert dict(config) == {}
    assert str(config) == ""

    # Delete key-list
    config = parser.parse("c=1 a=1,2,3")
    del config["a"]
    assert dict(config) == {"c": 1}
    assert str(config) == "c=1"

    # Delete key-list inside block
    config = parser.parse("c=1 block < a:2 b:4|5|6 >")
    del config["block"]["b"]
    assert dict(config) == {"c": 1, "block": {"a": 2}}
    assert str(config) == "c=1 block<a:2>"

    # Delete key-null
    config = parser.parse("c=1 a=")
    del config["a"]
    assert dict(config) == {"c": 1}
    assert str(config) == "c=1"


def test_config_invalid_rules(parser):
    """Test for rules that are incompatible with the assumptions made in the interpreter"""

    # key_value rule that returns more than one value
    with pytest.raises(ValueError):
        parser.parse("a = 1:2\n")

    # key_value rule that returns no value
    with pytest.raises(ValueError):
        parser.parse("a := \n")

    # key_value rule that has no "key" child node
    with pytest.raises(ValueError):
        parser.parse("! 1\n")


def test_config_invalid_operations(parser):
    """Test operations not supported by the configurations stored in a Config instance"""
    config = parser.parse("a=1")

    # Reading or removing a key that does not exist. Assigning to one adds it.
    with pytest.raises(KeyError):
        config["z"]
    with pytest.raises(KeyError):
        del config["z"]

    # A block can be created, but not replaced once it exists.
    config = parser.parse("blk<a:2>")
    with pytest.raises(SyntaxError):
        config["blk"] = {"a": 3}


def _check_added(parser, config, expected):
    """Assert the text of *config*, and that reading it back gives the same values.

    Text alone does not prove the types survive: several value types share a Python type.
    """
    assert str(config) == expected
    reparsed = parser.parse(expected)
    assert dict(reparsed) == dict(config)
    # Writing out what was just read back must not drift.
    assert str(reparsed) == expected


def test_config_add_key_value(parser):
    """Test adding a new scalar key"""
    config = parser.parse("a=1 b=2")
    config["z"] = 3

    assert config["z"] == 3
    _check_added(parser, config, "a=1 b=2 z=3")


def test_config_add_key_value_types(parser):
    """Test the value type chosen for a new key, for every type the grammar admits.

    These specify the registry order: ``logical`` over ``bool``, ``float`` over ``double``,
    ``complex`` over ``double_complex``, ``string`` over ``identifier``.
    """
    config = parser.parse("a=1")
    config["t1"] = True
    config["t2"] = 7
    config["t3"] = 1.5
    config["t4"] = 3 + 4j
    config["t5"] = "word"
    config["t6"] = Path("/x/y")

    # Note the missing spaces: the reconstructor separates two items only when the
    # characters either side of the join would otherwise run together into one word.
    _check_added(parser, config, 'a=1 t1=.true.t2=7 t3=1.5 t4=(3.0, 4.0)t5="word"t6=/x/y')


def test_config_add_key_list(parser):
    """Test adding a new list key, and that its elements stay individually editable"""
    config = parser.parse("a=1")
    config["z"] = [1, 2, 3]
    _check_added(parser, config, "a=1 z=1,2,3")

    # The new list is a ConfigList over the new nodes, so element updates reach the tree.
    config["z"][1] = 9
    _check_added(parser, config, "a=1 z=1,9,3")

    config["z"] = [4, 5, 6]
    _check_added(parser, config, "a=1 z=4,5,6")

    config["z"] = [1, 2]
    _check_added(parser, config, "a=1 z=1,2")


def test_config_add_heterogeneous_list(parser):
    """Test adding a list whose elements are of different types"""
    config = parser.parse("a=1")
    config["z"] = [1, "two", 3.5]

    assert config["z"] == [1, "two", 3.5]
    _check_added(parser, config, 'a=1 z=1,"two",3.5')


def test_config_add_key_null(parser):
    """Test adding a new key with no value"""
    config = parser.parse("a=1")
    config["z"] = None

    assert config["z"] is None
    _check_added(parser, config, "a=1 z=")

    # A valueless entry can become a valued one, but not a list.
    with pytest.raises(TypeError):
        config["z"] = [1, 2]
    config["z"] = 1
    _check_added(parser, config, "a=1 z=1")

    del config["z"]
    assert "z" not in config
    _check_added(parser, config, "a=1")


def test_config_add_key_block(parser):
    """Test creating a new block and filling it"""
    config = parser.parse("a=1")
    config["z"] = {"p": 1, "q": [2, 3]}

    assert dict(config["z"]) == {"p": 1, "q": [2, 3]}
    _check_added(parser, config, "a=1 z<p:1 q:2|3>")

    # The block is a live Config, so it can be edited and added to afterwards.
    config["z"]["p"] = 5
    config["z"]["r"] = 6
    _check_added(parser, config, "a=1 z<p:5 q:2|3 r:6>")


def test_config_add_empty_key_block(parser):
    """Test that a block can be created empty and filled later"""
    config = parser.parse("a=1")
    config["z"] = {}
    _check_added(parser, config, "a=1 z<>")

    config["z"]["p"] = 1
    _check_added(parser, config, "a=1 z<p:1>")


def test_config_add_into_block(parser):
    """Test adding keys inside a block, which uses a different syntax from the top level"""
    config = parser.parse("blk<a:2>")

    config["blk"]["b"] = 3
    assert str(config["blk"]) == "a:2 b:3"
    _check_added(parser, config, "blk<a:2 b:3>")

    config["blk"]["c"] = [3, 4]
    _check_added(parser, config, "blk<a:2 b:3 c:3|4>")

    # A key added at the top level of the same file uses the top-level syntax.
    config["d"] = 0
    _check_added(parser, config, "blk<a:2 b:3 c:3|4>d=0")


def test_config_add_into_empty_block(parser):
    """Test adding a key to an empty block, where there is no entry to copy a style from"""
    config = parser.parse("blk< >")
    assert dict(config["blk"]) == {}

    config["blk"]["x"] = 1
    _check_added(parser, config, "blk<x:1>")


def test_config_add_after_delete(parser):
    """Test that deleting a key and adding it again leaves exactly one entry"""
    config = parser.parse("a=1 b=2")
    del config["a"]
    config["a"] = 9

    # The re-added key goes to the end; what matters is that the original entry is gone.
    _check_added(parser, config, "b=2 a=9")

    # Deleting the only key of a block, then adding one back.
    config = parser.parse("blk<a:2>")
    del config["blk"]["a"]
    config["blk"]["c"] = 3
    _check_added(parser, config, "blk<c:3>")


def test_config_add_into_emptied_config(parser):
    """Test adding a key after every key has been deleted.

    An empty configuration prints as nothing, but its tree keeps the comments: they return.
    """
    config = parser.parse("a=1 b=2")
    for key in list(config):
        del config[key]
    assert str(config) == ""

    config["n"] = 1
    _check_added(parser, config, "n=1")


def test_config_add_string_quote_choice(parser):
    """Test that a new string is quoted with a character it does not itself contain"""
    config = parser.parse("a=1")

    config["y"] = "plain"
    config["z"] = 'has a " inside'

    assert config["z"] == 'has a " inside'
    _check_added(parser, config, 'a=1 y="plain"z=\'has a " inside\'')


def test_config_add_key_errors(parser):
    """Test the ways adding a key can fail"""
    config = parser.parse("a=1")

    # Keys have to be usable as a name in the file.
    for key in ("", "a b", "2fast", "a-b", "a.b"):
        with pytest.raises(ValueError):
            config[key] = 1

    # A list needs at least two elements to be written as one.
    for value in ([], [1]):
        with pytest.raises(ValueError):
            config["z"] = value

    # No value type can hold any of these.
    for value in (object(), float("inf"), float("nan")):
        with pytest.raises(TypeError):
            config["z"] = value

    # A quoted string cannot hold both quote characters, since values are not escaped.
    with pytest.raises(TypeError):
        config["z"] = "has 'one' and \"the other\""

    # This grammar has no valueless assignment inside a block.
    config = parser.parse("blk<a:2>")
    with pytest.raises(TypeError):
        config["blk"]["z"] = None

    # None of the above may have changed the file.
    assert str(config) == "blk<a:2>"


def test_config_add_idempotent(parser):
    """Test that writing a configuration out is repeatable and stable across a re-parse"""
    config = parser.parse("a=1 blk<b:2>")
    config["z"] = [1, 2]
    config["blk"]["y"] = 3

    first = str(config)
    assert str(config) == first

    reparsed = parser.parse(first)
    reparsed["w"] = 4
    again = parser.parse(str(reparsed))
    assert str(again) == str(reparsed)


def test_config_add_no_node_reuse(parser):
    """Test that assigning one key's value to another does not make them share tree nodes"""
    config = parser.parse("x=1 y=2,3")

    config["p"] = config["x"]
    config["q"] = config["y"]
    assert config._store.refs["p"] is not config._store.refs["x"]
    assert config._store.refs["q"] is not config._store.refs["y"]

    config["p"] = 9
    config["q"][0] = 9
    assert config["x"] == 1
    assert config["y"] == [2, 3]
    _check_added(parser, config, "x=1 y=2,3 p=9 q=9,3")


def test_config_dict_methods(parser):
    """Test the dict methods ``dict`` implements without going through __setitem__.

    A ``pop`` then an assignment would leave the old entry and add a second: key twice.
    """
    config = parser.parse("a=1 b=2")

    assert config.pop("a") == 1
    assert str(config) == "b=2"
    config["a"] = 5
    _check_added(parser, config, "b=2 a=5")

    assert config.get("a") == 5
    assert config.get("nope") is None
    assert config.get("nope", "fallback") == "fallback"

    assert config.pop("nope", "fallback") == "fallback"
    with pytest.raises(KeyError):
        config.pop("nope")

    config.update({"c": 3}, d=4)
    _check_added(parser, config, "b=2 a=5 c=3 d=4")

    assert config.setdefault("c", 99) == 3
    assert config.setdefault("e", 5) == 5
    _check_added(parser, config, "b=2 a=5 c=3 d=4 e=5")

    config |= {"f": 6}
    _check_added(parser, config, "b=2 a=5 c=3 d=4 e=5 f=6")

    assert config.popitem() == ("f", 6)
    _check_added(parser, config, "b=2 a=5 c=3 d=4 e=5")

    config.clear()
    assert str(config) == ""


def test_config_copy(parser) -> None:
    """Test that a copy of a configuration is its data, and leaves its file as it was.

    Copied as any dict subclass is, a ``Config`` wrote every entry into the file again.
    """
    text = "a=1 b=2,3 block<c:4>"
    config = parser.parse(text)

    for duplicate in (copy.copy(config), copy.deepcopy(config), pickle.loads(pickle.dumps(config))):
        assert duplicate == {"a": 1, "b": [2, 3], "block": {"c": 4}}
        assert type(duplicate) is dict
    assert str(config) == text


def test_config_list_operations(parser):
    """Test that every list operation is written through to the file"""
    config = parser.parse("a=1,2,3")
    values = config["a"]

    for operation, written in (
        (lambda: values.append(4), "a=1,2,3,4"),
        (lambda: values.extend([5]), "a=1,2,3,4,5"),
        (lambda: values.insert(0, 0), "a=0,1,2,3,4,5"),
        (lambda: values.remove(1), "a=0,2,3,4,5"),
        (lambda: values.pop(), "a=0,2,3,4"),
        (lambda: values.__delitem__(0), "a=2,3,4"),
        (lambda: values.__iadd__([5]), "a=2,3,4,5"),
        (lambda: values.reverse(), "a=5,4,3,2"),
        (lambda: values.sort(), "a=2,3,4,5"),
        (lambda: values.__imul__(2), "a=2,3,4,5,2,3,4,5"),
        (lambda: values.__delitem__(slice(2, None)), "a=2,3"),
    ):
        operation()
        assert str(config) == written
        assert config["a"] == parser.parse(written)["a"]

    # A list keeps at least two elements
    for operation in (values.pop, values.clear):
        with pytest.raises(ValueError, match="at least two elements"):
            operation()
    assert str(config) == "a=2,3"
    assert values == [2, 3]


def test_config_list_growth_keeps_the_type_of_its_elements(parser) -> None:
    """Test that a list of one type gains only that type, and a mixed list any.

    A model reading the list into an array of one type would misread, or refuse, another.
    """
    config = parser.parse('a=1,2 b=1,"two"')

    with pytest.raises(TypeError, match="whose elements are all of type int"):
        config["a"].append("x")
    with pytest.raises(TypeError, match="whose elements are all of type int"):
        config["a"] = [1, 2, 3.5]
    config["b"].append(3.5)

    assert str(config) == 'a=1,2 b=1,"two",3.5'
    assert config["a"] == [1, 2]


def test_config_grammar_cache(parser):
    """Test that a grammar is compiled once, since that costs far more than parsing"""
    first = parser.parse("a=1")
    second = parser.parse("a=1")
    assert first._store.ctx.grammar is second._store.ctx.grammar


def test_config_case_insensitive(case_parser):
    """Test config files whose keys are case insensitive"""
    config = case_parser.parse("a = 1\n")

    assert config["a"] == config["A"]

    config["a"] = 2
    assert config["A"] == 2

    config["A"] = 3
    assert config["a"] == 3

    del config["a"]
    assert "a" not in config
    assert "A" not in config


class WrongParser(ConfigParser):
    """Parser with an incorrect grammar where keys are not terminals."""

    @property
    def grammar(self) -> str:
        return """
    start: key_value

    key_value: key "=" value
    key: integer

    ?value: logical

    %import config.logical
    %import config.integer

    %import common.WS
    %ignore WS
"""


@pytest.fixture()
def wrong_parser():
    """Fixture instantiating the incorrect parser."""
    return WrongParser()


def test_config_wrong_key_rule(wrong_parser):
    """Test incorrect case where keys are not terminals"""
    with pytest.raises(TypeError):
        wrong_parser.parse("10=.true.")


class TemplateParser(ConfigParser):
    """Parser overriding the text used for a new entry, to exercise the override path."""

    @property
    def grammar(self) -> str:
        return TOY_GRAMMAR

    @property
    def entry_templates(self):
        # This grammar discards whitespace with %ignore, so a template can only spell the
        # same text the grammar itself derives. What these pin is that the override is
        # compiled and used at all; that a template can *change* the text is covered
        # against a real format, in test_nuopc_config.py.
        return {("start", "key_value"): "{key}={value}", ("block", "key_value"): "{key}:{value}"}


def test_config_entry_template_override():
    """Test that a parser-declared template is used"""
    parser = TemplateParser()

    config = parser.parse("a=1")
    config["z"] = "word"
    _check_added(parser, config, 'a=1 z="word"')

    config = parser.parse("blk<a:2>")
    config["blk"]["b"] = 3
    _check_added(parser, config, "blk<a:2 b:3>")


def test_config_entry_template_used_without_a_donor():
    """Test that the declared template is used for an entry with no neighbour.

    An empty block is the case that reaches it: no entry in it, and no sibling block.
    """
    parser = TemplateParser()

    config = parser.parse("a=1 blk<>")
    config["blk"]["b"] = 3
    _check_added(parser, config, "a=1 blk<b:3>")


def test_config_add_string_that_reads_as_another_type():
    """Test that a string the grammar would read as a boolean is written quoted.

    The bare word ``True`` would read back as a boolean, so the string needs its quotes.
    """
    parser = TemplateParser()

    config = parser.parse("a=1")
    config["z"] = "True"
    assert config["z"] == "True"
    _check_added(parser, config, 'a=1 z="True"')

    # A string that is not a valid bare word likewise falls back to being quoted.
    config = parser.parse("a=1")
    config["z"] = "a string"
    _check_added(parser, config, 'a=1 z="a string"')


class BrokenTemplateParser(TemplateParser):
    """Parser whose template does not fit the grammar, to exercise the refusal."""

    @property
    def entry_templates(self):
        # Declared for the block, because that is the container an empty one gives us: a
        # template is only tried where there is no entry of the kind to copy.
        return {("block", "key_value"): "{key} <<>> {value}"}


def test_config_a_template_that_does_not_fit_the_grammar_writes_nothing():
    """Test that nothing is derived from the grammar behind a template that is wrong.

    The text is parsed first: a refused template is an error and leaves the file as it was.
    """
    parser = BrokenTemplateParser()

    config = parser.parse("a=1 blk<>")
    with pytest.raises(UnsupportedEntryError, match="cannot store 3 as 'b'"):
        config["blk"]["b"] = 3

    _check_added(parser, config, "a=1 blk<>")


class BlocklessParser(ConfigParser):
    """Parser for a grammar with no block rule, so it keeps a single start symbol."""

    @property
    def entry_templates(self):
        return {("start", "key_value"): "{key}={value}"}

    @property
    def grammar(self) -> str:
        return """
    start: key_value+

    key_value: key equal value
    equal: "="

    ?value: integer

    %import config.key
    %import config.integer

    %import common.WS
    %ignore WS
"""


def test_config_blockless_grammar():
    """Test that a grammar without a block rule still compiles and accepts new keys.

    ``block`` is a second start symbol only when the grammar has such a rule.
    """
    parser = BlocklessParser()
    config = parser.parse("a=1")

    config["z"] = 2
    _check_added(parser, config, "a=1 z=2")


def test_config_string_quote_switching(parser):
    """Test that updating a string picks a quote character the value does not contain.

    Values are wrapped verbatim, so keeping the original quote would not parse.
    """
    config = parser.parse("a='x'b=\"y\"")

    # The quote already in use is kept when the value allows it.
    config["a"] = "plain"
    assert str(config) == "a='plain'b=\"y\""

    # It is switched when the value contains it.
    config["a"] = "has ' inside"
    _check_added(parser, config, 'a="has \' inside"b="y"')

    config["b"] = 'has " inside'
    _check_added(parser, config, "a=\"has ' inside\"b='has \" inside'")

    # A value containing both cannot be written at all, and nothing is changed.
    with pytest.raises(TypeError):
        config["a"] = "has ' and \""
    _check_added(parser, config, "a=\"has ' inside\"b='has \" inside'")


def test_config_non_finite_floats(parser):
    """Test that infinities and NaNs are refused rather than written as bare words.

    No supported format reads ``inf`` or ``nan`` back as a number.
    """
    config = parser.parse("a=1.0 b=(1.0, 2.0) c=1.0d0")

    for key in ("a", "b", "c"):
        for value in (float("inf"), float("-inf"), float("nan")):
            with pytest.raises(TypeError):
                config[key] = value if key != "b" else complex(value, 0.0)

    # None of the refused assignments changed the file.
    assert str(config) == "a=1.0 b=(1.0, 2.0)c=1.0d0"


class HeaderParser(ConfigParser):
    """Parser for headers naming a block by a chain of keys, as an FMS field table does.

    Headers for one type merge into one block with no body in the file, so a new name has to
    be written as a whole header.
    """

    @property
    def block_rules(self) -> tuple[str, ...]:
        return ("block", "name_body")

    @property
    def entry_templates(self):
        return {("block", "key_value"): '\n  "{key}", {value}', ("start", "key_block"): '"{keys:", "}"/\n'}

    @property
    def grammar(self) -> str:
        return """
    start: (header | blank_line)*
    header: ws* "\\"" key "\\"" comma ws* name_body -> key_block
    name_body: name
    name: "\\"" key "\\"" block closer -> key_block
    block: (pair | record)*
    pair: NEWLINE ws* "\\"" key "\\"" comma ws* string -> key_value
    record: NEWLINE ws* "\\"" key "\\"" comma ws* named_assignments -> key_value
    closer: ws* "/" ws* NEWLINE
    comma: ws* ","
    blank_line: ws* NEWLINE

    %import config.key
    %import config.string
    %import config.named_assignments
    %import config.ws
    %import config.NEWLINE
"""


def test_config_add_a_block_through_a_chain_of_keys() -> None:
    """Test a new name added to a type whose headers are merged.

    The header goes after the type's last, and its block is filled like the block above.
    """
    text = '"tracer", "a"\n  "x", \'1\' /\n"tracer", "b"\n  "y", \'2\' /\n"diag", "q"\n  "w", \'4\' /\n'
    config = HeaderParser().parse(text)
    held = config["tracer"]

    held["c"] = {"z": "3"}

    added = '"tracer", "c"\n  "z", \'3\' /\n'
    assert str(config) == text.replace('"diag"', added + '"diag"')
    assert held is config["tracer"]
    assert held["c"] == {"z": "3"}
    assert dict(HeaderParser().parse(str(config))) == dict(config)


def test_config_headers_of_a_type_merge_where_the_first_entry_is_read() -> None:
    """Test that a chain is one block spelled over several headers, whichever entry is read.

    Read as a repeated key, the second name was lost, and assigning to it wrote a header.
    """

    class First(HeaderParser):
        @property
        def repeated_keys(self) -> str:
            return "first"

    text = '"tracer", "a"\n  "x", \'1\' /\n"tracer", "b"\n  "y", \'2\' /\n'
    config = First().parse(text)

    assert dict(config) == {"tracer": {"a": {"x": "1"}, "b": {"y": "2"}}}
    with pytest.raises(SyntaxError):
        config["tracer"]["b"] = {"y": "3"}
    assert str(config) == text


def test_config_records_written_one_entry_each() -> None:
    """Test a method an FMS field table writes one line per record, read as a list of them.

    A record is replaced whole; a new one is written as a copy of its neighbour.
    """
    text = '"tracer", "a"\n  "rayleigh","Str","i=1,j=9"\n  "rayleigh","Str","i=2,j=9" /\n'
    config = HeaderParser().parse(text)
    records = config["tracer"]["a"]["rayleigh"]

    records[0] = {**records[0], "i": 5}
    records.insert(0, {"value": "Str", "i": 0, "j": 9})
    records[2] = {**records[2], "j": 8}

    assert str(config) == (
        '"tracer", "a"\n  "rayleigh","Str","i=0,j=9"\n  "rayleigh","Str","i=5,j=9"\n  "rayleigh","Str","i=2,j=8" /\n'
    )
    assert dict(HeaderParser().parse(str(config))) == dict(config)

    config["tracer"]["a"]["profile"] = [{"value": "fixed", "v": 1.5}]
    del config["tracer"]["a"]["rayleigh"]

    assert str(config) == '"tracer", "a"\n  "profile","fixed","v=1.5" /\n'
    assert dict(HeaderParser().parse(str(config))) == dict(config)


def test_config_rename_key(parser) -> None:
    """Test that a renamed key keeps its place and its value, and reads back as renamed."""
    config = parser.parse("a=1 b=2,3 c=4")
    held = config["b"]

    config.rename("b", "z")
    held.append(5)

    assert list(config) == ["a", "z", "c"]
    _check_added(parser, config, "a=1 z=2,3,5 c=4")

    with pytest.raises(ValueError, match="already such a key"):
        config.rename("a", "c")
    with pytest.raises(ValueError, match="Not a valid configuration key"):
        config.rename("a", "not a key")
    assert str(config) == "a=1 z=2,3,5 c=4"


@pytest.mark.parametrize(
    ("name", "text", "path", "value", "written"),
    [
        ("fortran_nml", "&g\n a = 1\n b = ! why\n c =\n/\n", ("g", "b"), 3, "&g\n a = 1\n b = 3 ! why\n c =\n/\n"),
        ("fortran_nml", "&g\n c =\n/\n", ("g", "c"), "s", '&g\n c = "s"\n/\n'),
        ("nuopc_config", "a:\nb: 2\n", ("a",), 7, "a: 7\nb: 2\n"),
        ("nuopc_config", "a: 1\nb:\nc:2\n", ("b",), 5, "a: 1\nb: 5\nc:2\n"),
        ("nuopc_config", "a:1\nb:\nc: 2\nd: 3\n", ("b",), 5, "a:1\nb:5\nc: 2\nd: 3\n"),
        ("nuopc_config", "T::\n  x =\n  y = 1\n::\n", ("T", "x"), 2.5, "T::\n  x = 2.5\n  y = 1\n::\n"),
        ("rose_conf", "[s]\nA=1\nB=\n", ("s", "B"), "2", "[s]\nA=1\nB=2\n"),
        ("rose_conf", "B =\r\nC=1\r\n", ("B",), "x", "B =x\r\nC=1\r\n"),
    ],
    ids=[
        "fortran-comment",
        "fortran-string",
        "nuopc",
        "nuopc-above",
        "nuopc-above-tight",
        "nuopc-table",
        "rose",
        "rose-crlf",
    ],
)
def test_a_valueless_key_takes_a_value_where_it_stands(name, text, path, value, written) -> None:
    """Test that a shipped format writes a value into a valueless entry, on its line.

    The line keeps its indentation, its comment and its place, and reads back as the value.
    """
    parser = PARSERS[name]()
    config = parser.parse(text)
    *blocks, key = path
    target = config
    for block in blocks:
        target = target[block]

    target[key] = value

    assert str(config) == written
    reread = parser.parse(written)
    for block in blocks:
        reread = reread[block]
    assert reread[key] == value and type(reread[key]) is type(value)


@pytest.mark.parametrize(
    ("name", "text", "path", "new", "written"),
    [
        ("fortran_nml", "&g\n a = 1 ! why\n/\n", ("g", "a"), "Alpha", "&g\n Alpha = 1 ! why\n/\n"),
        (
            "mom6_input",
            "KPP%\nA = 1 ! c\n%KPP\nB = 2\n",
            ("KPP",),
            "EPBL",
            "KPP%\nA = 1 ! c\n%KPP\nB = 2\n".replace("KPP", "EPBL"),
        ),
        ("nuopc_config", "T::\n  x = 1\n::\n", ("T",), "U", "U::\n  x = 1\n::\n"),
        ("rose_conf", "[s]\n!!A=0\n", ("s", "!!A"), "A", "[s]\nA=0\n"),
        ("rose_conf", "# why\n[!s]\nA=0\n", ("!s",), "s", "# why\n[s]\nA=0\n"),
    ],
    ids=["fortran", "mom6-block", "nuopc-table", "rose-setting", "rose-section"],
)
def test_a_key_is_renamed_where_it_stands(name, text, path, new, written) -> None:
    """Test that a shipped format rewrites a key, of a setting or of a block, in place."""
    config = PARSERS[name]().parse(text)
    *blocks, key = path
    target = config
    for block in blocks:
        target = target[block]

    target.rename(key, new)

    assert str(config) == written


def test_a_namelist_group_written_twice_is_renamed_in_both_places() -> None:
    """Test that both occurrences are renamed, and each knows the key it now lives under."""
    config = PARSERS["fortran_nml"]().parse("&g\n x = 1\n/\n&g\n y = 2\n/\n")

    config.rename("g", "h")

    assert str(config) == "&h\n x = 1\n/\n&h\n y = 2\n/\n"
    assert [block._parent[1] for block in config["H"]] == ["H", "H"]


def test_load_and_save_use_utf_8_whatever_the_locale(tmp_path: Path) -> None:
    """Test that a non-ASCII value survives a locale whose default encoding is ASCII.

    Without an encoding of its own, ``open`` decodes with the locale's, and fails here.
    """
    source = tmp_path / "rose-app.conf"
    source.write_bytes("[env]\nNAME=\u00c1\n".encode())
    code = (
        "import sys\n"
        "from access.config import RoseConfParser\n"
        "config = RoseConfParser().load(sys.argv[1])\n"
        "config['env']['NAME'] = '\\u00c9'\n"
        "config.save(sys.argv[2])\n"
    )

    result = run_in_ascii_locale(code, str(source), str(tmp_path / "out.conf"))

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out.conf").read_bytes() == "[env]\nNAME=\u00c9\n".encode()
