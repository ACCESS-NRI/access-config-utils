# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Shared scaffolding for the parser tests.

Three things are shared.

The **fakes and node builders** are what lets a test file isolate its own module. Every
module's test file fakes the collaborators it imports from elsewhere in ``access.config``,
and never fakes anything from lark: ``Tree`` and ``Token`` are built for real here, because
handing a function its input is not mocking it, and it is what makes the awkward branches
reachable. ``test_parser.py`` is the one exception -- it drives the whole stack on purpose.

The **shipped grammars** are compiled once, for the five modules whose collaborator is a
lark object and so cannot be faked.

The **toy grammar** is what ``test_parser.py`` drives and what those five use when any real
grammar will do. It is deliberately unlike any real format: it exercises every value type at
once, every entry category, and three rules aliased to the wrong category.
"""

import contextlib
import errno
import os
import stat
import subprocess
import sys
import threading
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from lark import Token, Tree
from lark.exceptions import UnexpectedInput

from access.config.entry_render import iter_entry_snippets
from access.config.entry_style import EntryStyle
from access.config.field_table import FieldTableParser
from access.config.fortran_nml import FortranNMLParser
from access.config.grammar_compiled import compile_grammar
from access.config.grammar_values import UnsupportedEntryError
from access.config.mom6_input import MOM6InputParser, MOM6OverrideParser
from access.config.nuopc_config import NUOPCParser
from access.config.nuopc_runseq import NUOPCRunSeqParser
from access.config.parser import ConfigParser
from access.config.rose_conf import RoseConfParser
from access.config.tree_reader import EntryRef

PARSERS = {
    "fortran_nml": FortranNMLParser,
    "mom6_input": MOM6InputParser,
    "mom6_override": MOM6OverrideParser,
    "nuopc_config": NUOPCParser,
    "nuopc_runseq": NUOPCRunSeqParser,
    "field_table": FieldTableParser,
    "rose_conf": RoseConfParser,
}

# The entry text each parser writes for each container and category it supports, with no
# neighbouring entry to copy a style from: what it declares in ``entry_templates``. A
# combination absent from this table is one the parser declares nothing for.
CANONICAL = {
    ("nuopc_config", "start", "key_value"): "NEWKEY: 7\n",
    ("nuopc_config", "start", "key_list"): "NEWKEY: 1 2 3\n",
    ("nuopc_config", "start", "key_block"): "NEWKEY::\n::\n",
    ("nuopc_config", "start", "key_null"): "NEWKEY:\n",
    ("nuopc_config", "block", "key_value"): " NEWKEY = 7\n",
    ("nuopc_config", "block", "key_list"): " NEWKEY = 1:2:3\n",
    ("nuopc_config", "block", "key_null"): " NEWKEY =\n",
    ("mom6_input", "start", "key_value"): "NEWKEY = 7\n",
    ("mom6_input", "start", "key_list"): "NEWKEY = 1, 2, 3\n",
    ("mom6_input", "start", "key_block"): "NEWKEY%\n%NEWKEY\n",
    ("mom6_input", "block", "key_value"): "NEWKEY = 7\n",
    ("mom6_input", "block", "key_list"): "NEWKEY = 1, 2, 3\n",
    ("mom6_override", "start", "key_value"): "#override NEWKEY = 7\n",
    ("mom6_override", "start", "key_list"): "#override NEWKEY = 1, 2, 3\n",
    ("mom6_override", "start", "key_block"): "NEWKEY%\n%NEWKEY\n",
    ("mom6_override", "block", "key_value"): "#override NEWKEY = 7\n",
    ("mom6_override", "block", "key_list"): "#override NEWKEY = 1, 2, 3\n",
    ("fortran_nml", "start", "key_block"): "&NEWKEY\n/\n",
    ("fortran_nml", "block", "key_value"): "NEWKEY = 7\n",
    ("fortran_nml", "block", "key_list"): "NEWKEY = 1, 2, 3\n",
    ("fortran_nml", "block", "key_null"): "NEWKEY =\n",
    ("nuopc_runseq", "start", "key_value"): "NEWKEY::\nATM\n::\n",
    ("nuopc_runseq", "start", "key_list"): "NEWKEY::\n@3600\nATM\n@\n::\n",
    ("nuopc_runseq", "start", "key_null"): "NEWKEY::\n::\n",
    # A method line starts with its line break, and is indented.
    ("field_table", "block", "key_value"): '\n  "NEWKEY", "7"',
    ("field_table", "block", "key_list"): "\n  NEWKEY = 1, 2, 3",
    ("rose_conf", "start", "key_value"): "NEWKEY=ATM\n",
    ("rose_conf", "start", "key_null"): "NEWKEY=\n",
    # A new section is parted from what is above it by a blank line.
    ("rose_conf", "start", "key_block"): "\n[NEWKEY]\n",
    ("rose_conf", "block", "key_value"): "NEWKEY=ATM\n",
    ("rose_conf", "block", "key_null"): "NEWKEY=\n",
}

# The same for a chain of keys, keyed by how many keys there are: the Fortran ``a%b = 1``
# is a block for ``a`` holding an entry for ``b``. Written with the keys "A", "B" and "C".
# Absent combinations are again ones the grammar cannot express.
CHAIN_CANONICAL = {
    ("fortran_nml", "block", "key_value", 2): "A%B = 7\n",
    ("fortran_nml", "block", "key_list", 2): "A%B = 1, 2, 3\n",
    ("fortran_nml", "block", "key_null", 2): "A%B =\n",
    ("fortran_nml", "block", "key_value", 3): "A%B%C = 7\n",
    # A field table header: a field type, a model and a field, opening a block of methods.
    ("field_table", "start", "key_block", 3): '"A", "B", "C"/\n',
}

VALUES = {"key_value": 7, "key_list": [1, 2, 3], "key_null": None, "key_block": {}}

# Values for a format whose only value type is text, which holds no number.
TEXT_VALUES = {"key_value": "ATM", "key_list": ["@3600", "ATM", "@"], "key_null": None, "key_block": {}}


def canonical_rows(grammar: str) -> list[tuple[str, str, str]]:
    """Return ``(container, category, expected)`` for one grammar's rows of ``CANONICAL``.

    Each format's test module parametrises over its own rows.
    """
    return [(container, category, text) for (name, container, category), text in CANONICAL.items() if name == grammar]


def chain_rows(grammar: str) -> list[tuple[str, str, int, str]]:
    """Return ``(container, category, depth, expected)`` for one grammar's chain rows."""
    return [
        (container, category, depth, text)
        for (name, container, category, depth), text in CHAIN_CANONICAL.items()
        if name == grammar
    ]


def assert_canonical_entry(
    parser: ConfigParser,
    container: str,
    category: str,
    expected: str,
    values: Mapping[str, Any] = VALUES,
    keys: Sequence[str] = ("NEWKEY",),
) -> None:
    """Assert the entry text a parser writes for a kind of entry the file has none of.

    The first candidate that parses in *container* has to be *expected*, which pins the
    template, the value type chosen and the rendering against a real grammar. *values*
    gives the value to write per category where the usual cannot be held; *keys* the path.
    """
    compiled = compile_grammar(parser.grammar, parser.algorithm)
    candidates = iter_entry_snippets(
        category,
        keys,
        values[category],
        EntryStyle(),
        parser.entry_templates.get((container, category)),
        compiled.info.value_rules,
    )
    for text in candidates:
        try:
            parsed = compiled.lark.parse(text, start=container)
        except UnexpectedInput:
            continue
        # The text must yield that category.
        categories = {node.data for node in parsed.iter_subtrees()} | {parsed.data}
        assert category in categories
        assert text == expected
        return
    pytest.fail("No candidate parses")


TOY_GRAMMAR = """
    // Made-up grammar taylored to test the different building blocks
    // of the configuration parsers.
    start: (key_block|outer_key_value|outer_key_list|key_null|wrong_key_value1|wrong_key_value2|wrong_key_value3)+

    key_null: key equal
    outer_key_value: key equal value -> key_value
    outer_key_list: key equal value ("," value)* -> key_list
    equal: "="
    key_block: key "<" block ">"
    block: (block_key_value| block_key_list)*
    block_key_value: key colon value -> key_value
    block_key_list: key colon value ("|" value)* -> key_list
    colon: ":"
 
    // This rule will trip the interpreter because there is more than one value
    // (the alias should therefore be key_list)
    ?wrong_key_value1:  key equal value (":" value)* -> key_value

    // This rule will trip the interpreter because there is no value
    // (the alias should therefore be key_null)
    ?wrong_key_value2:  key colon equal -> key_value

    // This rule will trip the interpreter because there is no "key" child node
    ?wrong_key_value3:  "!" value -> key_value

    ?value: logical
         | bool
         | integer
         | float
         | double
         | complex
         | double_complex
         | identifier
         | string
         | path

    %import config.key
    %import config.logical
    %import config.bool
    %import config.integer
    %import config.float
    %import config.double
    %import config.complex
    %import config.double_complex
    %import config.identifier
    %import config.string
    %import config.path

    %import common.WS
    %ignore WS
"""


# What the toy grammar writes for each kind of entry it has: whitespace is discarded, so
# the entries are written tight.
TOY_TEMPLATES = {
    ("start", "key_null"): "{key}=",
    ("start", "key_value"): "{key}={value}",
    ("start", "key_list"): "{key}={value},{value}",
    ("start", "key_block"): "{key}<>",
    ("block", "key_value"): "{key}:{value}",
    ("block", "key_list"): "{key}:{value}|{value}",
}


class Parser(ConfigParser):
    """Parser using the grammar defined above, with case sensitive keys."""

    @property
    def entry_templates(self) -> Mapping[tuple[str, str], str]:
        return TOY_TEMPLATES

    @property
    def grammar(self) -> str:
        return TOY_GRAMMAR


@pytest.fixture(scope="module")
def parser():
    """Fixture instantiating the parser"""
    return Parser()


class CaseParser(ConfigParser):
    """Parser using the grammar defined above, with case insensitive keys."""

    @property
    def key_case(self) -> str:
        return "upper"

    @property
    def entry_templates(self) -> Mapping[tuple[str, str], str]:
        return TOY_TEMPLATES

    @property
    def grammar(self) -> str:
        return TOY_GRAMMAR


@pytest.fixture(scope="module")
def case_parser():
    return CaseParser()


# --- Real lark nodes, built directly ---
#
# Not fakes: these are the classes the parser itself produces. Building one is constructing
# the input to the function under test, which is what lets a module be exercised without
# compiling a grammar to reach the shape wanted.


def value_node(rule: str = "integer", text: str = "1") -> Tree:
    """Return a value-type rule node: a rule ``Tree`` over a single ``Token``."""
    return Tree(rule, [Token("VALUE", text)])


def key_node(name: str = "a") -> Tree:
    """Return a ``key`` rule node holding *name*."""
    return Tree("key", [Token("CNAME", name)])


def entry_node(category: str, key: str = "a", *children: Tree | Token) -> Tree:
    """Return an entry rule node: a ``key`` child followed by whatever the entry holds.

    *category* names the rule; *children* are value nodes, a ``block``, whitespace.
    """
    return Tree(category, [key_node(key), *children])


def ws_node(text: str = " ") -> Tree:
    """Return a ``ws`` rule node holding *text*."""
    return Tree("ws", [Token("WS_INLINE", text)])


# --- Fakes for collaborators inside the package ---
#
# Hand-rolled rather than ``Mock(spec=...)``: the house style declares instance state as
# bare annotations, so those names are not class attributes and ``spec`` rejects every one
# of them. Each fake records what it was asked to do, so a test can assert the arguments it
# received rather than a call count.


class RepetitionInfo:
    """Stands in for ``GrammarInfo``, reporting every rule a plain repetition.

    As a namelist group's block is, so a deletion in a fake nested config stays put.
    """

    value_rules: frozenset[str] = frozenset()

    def is_repetition_rule(self, name: str) -> bool:
        """Report that *name* is a plain repetition."""
        return True


class FakeContext:
    """Stands in for a ``ParseContext`` where only its settings are needed."""

    def __init__(
        self,
        *,
        info: Any = None,
        lark: Any = None,
        block_rules: tuple[str, ...] = ("block",),
        repeated_blocks: str = "merge",
        repeated_keys: str = "last",
        null_values: str = "replace",
        key_case: str = "keep",
    ) -> None:
        self.key_case = key_case
        self.info = info if info is not None else RepetitionInfo()
        self.lark = lark
        self.entry_templates: dict[tuple[str, str], str] = {}
        self.block_rules = block_rules
        self.repeated_blocks = repeated_blocks
        self.repeated_keys = repeated_keys
        self.null_values = null_values

    def accepts_key(self, text: str) -> bool:
        """Accept the names a grammar using ``config.key`` would: identifiers."""
        return text.isidentifier()

    def normalise_key(self, key: str) -> str:
        """Normalise as a real ``ParseContext`` would."""
        return {"keep": key, "upper": key.upper(), "lower": key.lower()}[self.key_case]


class FakeStore:
    """Stands in for a ``ConfigStore``, recording what ``Config`` asks of it.

    Args:
        refs: The entries the store reports, keyed by normalised key.
        ctx: The context to expose; a case-sensitive ``FakeContext`` by default.
        added: References ``add_path`` should return, keyed by key, or by key path for a
            chain, for a test adding one.
        refused: Key paths ``add_path`` refuses, as a format with no syntax for them would.
        text: What ``render`` returns.
        reread: References ``reread`` should report, as though the tree had changed;
            the ones already held when not given.
    """

    def __init__(
        self,
        refs: dict[str, EntryRef] | None = None,
        *,
        ctx: Any = None,
        added: dict[Any, EntryRef] | None = None,
        refused: Collection[tuple[str, ...]] = (),
        text: str = "<rendered>",
        reread: dict[str, EntryRef] | None = None,
    ) -> None:
        self.refs = refs if refs is not None else {}
        self.ctx = ctx if ctx is not None else FakeContext()
        self.fallback_style = EntryStyle()
        self.tree = Tree("block", [])
        self.addable = True
        self.calls: list[tuple[str, Any]] = []
        self._added = added or {}
        self._refused = set(refused)
        self._text = text
        self._reread = reread

    def child(self, ref: EntryRef, index: int = 0) -> "FakeStore":
        """Return a store over the occurrence of the block *ref* names."""
        self.calls.append(("child", (ref, index) if index else ref))
        return FakeStore(ctx=self.ctx)

    def replace(self, key: str, value: Any, origins: Any = None) -> None:
        """Record the replacement, and the old element each new value stands in for."""
        call = (key, value)
        self.calls.append(("replace", call if origins is None else (*call, list(origins))))

    def add_path(self, raw_keys: Sequence[str], value: Any, category: Any = None) -> EntryRef:
        """Record the addition and return the reference declared for it, or refuse it.

        The category is recorded only when one is given, as it is for a record.
        """
        call = (tuple(raw_keys), value)
        self.calls.append(("add_path", call if category is None else (*call, category)))
        keys = tuple(self.ctx.normalise_key(key) for key in raw_keys)
        if keys in self._refused:
            raise UnsupportedEntryError(f"Refused {list(keys)}")
        self.refs[keys[0]] = self._added[keys[0] if len(keys) == 1 else keys]
        return self.refs[keys[0]]

    def created_block_style(self, entry: Tree | None = None) -> EntryStyle:
        """Return the style a block just created should inherit."""
        self.calls.append(("created_block_style", entry))
        return EntryStyle(indent="  ")

    def remove(self, key: str) -> None:
        """Record the removal and forget the reference."""
        self.calls.append(("remove", key))
        del self.refs[key]

    def rename(self, key: str, raw_key: str) -> None:
        """Record the renaming, and hold the reference under the new key, in its place."""
        self.calls.append(("rename", (key, raw_key)))
        new = self.ctx.normalise_key(raw_key)
        self.refs = {new if name == key else name: held for name, held in self.refs.items()}

    def reread(self, ref: EntryRef | None = None) -> dict[str, EntryRef]:
        """Record the request, and the reference the store was pointed at, if any."""
        self.calls.append(("reread", ref))
        if self._reread is not None:
            self.refs = self._reread
        return self.refs

    def file_order(self) -> list[tuple[str, int | None]]:
        """Return a pair per key, in the order the references are held."""
        self.calls.append(("file_order", None))
        return [(key, None) for key in self.refs]

    def render(self) -> str:
        """Return the canned text."""
        self.calls.append(("render", None))
        return self._text

    def asked(self, name: str) -> list[Any]:
        """Return the arguments of every call to *name*, in order."""
        return [args for called, args in self.calls if called == name]


class SavesAtomically:
    """What ``save`` does with the file it writes, the same for every configuration class.

    ``save`` is written three times, so a test file subclasses this, giving the fixture
    ``written``: a configuration, and the text it writes.
    """

    def test_a_new_file(self, written: tuple[Any, str], tmp_path: Path) -> None:
        """Test that a file that is not there yet is written."""
        config, text = written

        config.save(tmp_path / "new")

        assert (tmp_path / "new").read_bytes() == text.encode()

    def test_a_file_already_holding_the_text_is_not_written(self, written: tuple[Any, str], tmp_path: Path) -> None:
        """Test that the file, its time included, is left alone."""
        config, text = written
        target = tmp_path / "same"
        target.write_bytes(text.encode())
        os.utime(target, ns=(0, 0))
        inode = target.stat().st_ino

        config.save(target)

        assert (target.stat().st_ino, target.stat().st_mtime_ns) == (inode, 0)

    def test_a_file_is_replaced_and_keeps_its_mode(self, written: tuple[Any, str], tmp_path: Path) -> None:
        """Test that a new file with the old one's mode takes its place, leaving no copy."""
        config, text = written
        target = tmp_path / "old"
        target.write_text("old\n")
        target.chmod(0o640)
        inode = target.stat().st_ino

        config.save(target)

        assert target.read_bytes() == text.encode()
        assert stat.S_IMODE(target.stat().st_mode) == 0o640
        assert target.stat().st_ino != inode
        assert list(tmp_path.iterdir()) == [target]

    def test_a_symbolic_link_stays_one(self, written: tuple[Any, str], tmp_path: Path) -> None:
        """Test that the file a link points to is replaced, not the link."""
        config, text = written
        target, link = tmp_path / "target", tmp_path / "link"
        target.write_text("old\n")
        link.symlink_to(target)

        config.save(link)

        assert link.is_symlink()
        assert target.read_bytes() == text.encode()

    def test_a_symbolic_link_not_followed_is_replaced_by_the_file(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test that the link becomes a file with the text, and its target is left alone.

        The experiment generator commits what it edits, so the edit has to land in the link.
        """
        config, text = written
        (tmp_path / "shared").mkdir()
        (tmp_path / "repo").mkdir()
        target, link = tmp_path / "shared" / "config", tmp_path / "repo" / "config"
        target.write_text("old\n")
        target.chmod(0o640)
        link.symlink_to(target)

        config.save(link, follow_symlinks=False)

        assert not link.is_symlink()
        assert link.read_bytes() == text.encode()
        assert stat.S_IMODE(link.stat().st_mode) == 0o640
        assert target.read_text() == "old\n"
        assert list((tmp_path / "repo").iterdir()) == [link]

    def test_a_symbolic_link_not_followed_to_a_file_the_caller_may_not_write_is_replaced(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test that the link becomes a file its owner may read and write; its target stays.

        A link to a read-only file another user owns is the main case for not following one.
        """
        config, text = written
        (tmp_path / "shared").mkdir()
        (tmp_path / "repo").mkdir()
        target, link = tmp_path / "shared" / "config", tmp_path / "repo" / "config"
        target.write_text("old\n")
        target.chmod(0o044)
        link.symlink_to(target)

        with patch("os.access", side_effect=lambda name, _: Path(name) != target):
            config.save(link, follow_symlinks=False)

        assert not link.is_symlink()
        assert link.read_bytes() == text.encode()
        assert stat.S_IMODE(link.stat().st_mode) == 0o644
        target.chmod(0o644)
        assert target.read_text() == "old\n"
        assert list((tmp_path / "repo").iterdir()) == [link]

    def test_a_symbolic_link_not_followed_to_nothing_is_replaced_by_the_file(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test that a link to no file becomes a file, rather than creating its target."""
        config, text = written
        (tmp_path / "shared").mkdir()
        (tmp_path / "repo").mkdir()
        target, link = tmp_path / "shared" / "config", tmp_path / "repo" / "config"
        link.symlink_to(target)

        config.save(link, follow_symlinks=False)

        assert not link.is_symlink()
        assert link.read_bytes() == text.encode()
        assert not target.exists()

    @pytest.mark.parametrize("follow_symlinks", [True, False])
    def test_a_file_that_is_no_link_keeps_a_mode_without_leave_to_write(
        self, written: tuple[Any, str], tmp_path: Path, follow_symlinks: bool
    ) -> None:
        """Test that only what takes a link's place is given leave to read and write it."""
        config, text = written
        target = tmp_path / "old"
        target.write_text("old\n")
        target.chmod(0o444)

        with patch("os.access", return_value=True):
            config.save(target, follow_symlinks=follow_symlinks)

        assert target.read_bytes() == text.encode()
        assert stat.S_IMODE(target.stat().st_mode) == 0o444

    @pytest.mark.parametrize("follow_symlinks", [True, False])
    def test_a_file_that_is_no_link_the_caller_may_not_write_is_refused(
        self, written: tuple[Any, str], tmp_path: Path, follow_symlinks: bool
    ) -> None:
        """Test that a regular file is refused whether links are followed or not."""
        config, _ = written
        target = tmp_path / "old"
        target.write_text("old\n")
        inode = target.stat().st_ino

        with (
            patch("os.access", side_effect=lambda _, mode: mode != os.W_OK),
            pytest.raises(PermissionError),
        ):
            config.save(target, follow_symlinks=follow_symlinks)

        assert (target.read_text(), target.stat().st_ino) == ("old\n", inode)

    def test_a_symbolic_link_followed_to_a_file_the_caller_may_not_write_is_refused(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test that the file it points to is left alone, and the link stays one."""
        config, _ = written
        target, link = tmp_path / "target", tmp_path / "link"
        target.write_text("old\n")
        link.symlink_to(target)

        with (
            patch("os.access", side_effect=lambda _, mode: mode != os.W_OK),
            pytest.raises(PermissionError),
        ):
            config.save(link)

        assert link.is_symlink()
        assert target.read_text() == "old\n"

    def test_a_path_that_is_no_link_is_saved_alike_whether_links_are_followed_or_not(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test a relative path that is no link: replaced, or written over in place."""
        config, text = written
        target = tmp_path / "old"
        target.write_text("old\n")
        inode = target.stat().st_ino

        with contextlib.chdir(tmp_path):
            with patch("tempfile.mkstemp", side_effect=PermissionError(errno.EACCES, "Permission denied")):
                config.save("old", follow_symlinks=False)
            assert (target.read_bytes(), target.stat().st_ino) == (text.encode(), inode)

            target.write_text("old\n")
            config.save("old", follow_symlinks=False)

        assert target.read_bytes() == text.encode()
        assert target.stat().st_ino != inode
        assert list(tmp_path.iterdir()) == [target]

    def test_an_atomic_save_in_a_directory_taking_no_new_file_is_refused(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test that the file is left as it was, rather than written over in place."""
        config, _ = written
        target = tmp_path / "old"
        target.write_text("old\n")
        inode = target.stat().st_ino

        with (
            patch("tempfile.mkstemp", side_effect=PermissionError(errno.EACCES, "Permission denied")),
            pytest.raises(PermissionError),
        ):
            config.save(target, atomic=True)

        assert (target.read_text(), target.stat().st_ino) == ("old\n", inode)

    def test_a_link_not_followed_in_a_directory_taking_no_new_file_is_refused(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test that the file it points to is not written over instead, through the link."""
        config, _ = written
        target, link = tmp_path / "target", tmp_path / "link"
        target.write_text("old\n")
        link.symlink_to(target)

        with (
            patch("tempfile.mkstemp", side_effect=PermissionError(errno.EACCES, "Permission denied")),
            pytest.raises(PermissionError),
        ):
            config.save(link, follow_symlinks=False)

        assert link.is_symlink()
        assert target.read_text() == "old\n"

    def test_a_link_not_followed_to_no_regular_file_is_written_into(self, written: tuple[Any, str]) -> None:
        """Test a link to a pipe's write end, as ``/dev/stdout`` is: it is written into."""
        config, text = written
        read_end, write_end = os.pipe()
        try:
            config.save(f"/proc/self/fd/{write_end}", follow_symlinks=False)
            os.close(write_end)
            assert os.read(read_end, 1 << 16) == text.encode()
        finally:
            os.close(read_end)

    def test_a_failed_write_leaves_the_file_as_it_was(self, written: tuple[Any, str], tmp_path: Path) -> None:
        """Test a disk that fills during the write: the old text stays, and no copy."""
        config, _ = written
        target = tmp_path / "old"
        target.write_text("old\n")

        def full_disk(handle: int, mode: str) -> MagicMock:
            os.close(handle)
            stream = MagicMock()
            stream.__enter__.return_value.write.side_effect = OSError(errno.ENOSPC, "No space left on device")
            return stream

        with patch("os.fdopen", side_effect=full_disk), pytest.raises(OSError, match="No space left"):
            config.save(target)

        assert target.read_text() == "old\n"
        assert list(tmp_path.iterdir()) == [target]

    def test_the_new_file_is_on_the_disk_before_it_takes_the_old_ones_place(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test that the data is synced, so a crash after the rename cannot cut it short."""
        config, _ = written
        target = tmp_path / "old"
        target.write_text("old\n")

        with patch("os.fsync", wraps=os.fsync) as fsync:
            config.save(target)

        fsync.assert_called_once()

    def test_a_file_the_caller_may_not_write_is_refused(self, written: tuple[Any, str], tmp_path: Path) -> None:
        """Test a read-only file, which replacing it through its directory gets round."""
        config, _ = written
        target = tmp_path / "old"
        target.write_text("old\n")

        with (
            patch("os.access", side_effect=lambda _, mode: mode != os.W_OK),
            pytest.raises(PermissionError),
        ):
            config.save(target)

        assert target.read_text() == "old\n"
        assert list(tmp_path.iterdir()) == [target]

    def test_a_file_the_caller_may_not_read_is_replaced(self, written: tuple[Any, str], tmp_path: Path) -> None:
        """Test a write-only file: it is not read to see whether it holds the text."""
        config, text = written
        target = tmp_path / "same"
        target.write_bytes(text.encode())
        inode = target.stat().st_ino

        with patch("os.access", side_effect=lambda _, mode: mode != os.R_OK):
            config.save(target)

        assert target.read_bytes() == text.encode()
        assert target.stat().st_ino != inode

    def test_a_path_that_is_no_regular_file_is_written_into(self, written: tuple[Any, str]) -> None:
        """Test the write end of a pipe, which ``/dev/stdout`` is when output is piped.

        Resolved, its link names ``pipe:[...]``, which is not a path that exists.
        """
        config, text = written
        read_end, write_end = os.pipe()
        try:
            config.save(f"/proc/self/fd/{write_end}")
            os.close(write_end)
            assert os.read(read_end, 1 << 16) == text.encode()
        finally:
            os.close(read_end)

    def test_a_fifo_is_written_into_rather_than_read_or_replaced(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test a path that exists but is no regular file, as a terminal or a FIFO is.

        Reading it to compare would wait for a writer; replacing it would remove it.
        """
        config, text = written
        fifo = tmp_path / "fifo"
        os.mkfifo(fifo)
        received: list[bytes] = []
        reader = threading.Thread(target=lambda: received.append(fifo.read_bytes()), daemon=True)
        saver = threading.Thread(target=config.save, args=(fifo,), daemon=True)

        reader.start()
        saver.start()
        saver.join(timeout=10)
        reader.join(timeout=10)

        assert received == [text.encode()]
        assert stat.S_ISFIFO(fifo.stat().st_mode)

    def test_a_file_in_a_directory_taking_no_new_file_is_written_over(
        self, written: tuple[Any, str], tmp_path: Path
    ) -> None:
        """Test a file the user may write in a directory they may not: saved in place."""
        config, text = written
        target = tmp_path / "old"
        target.write_text("old\n")
        inode = target.stat().st_ino

        with patch("tempfile.mkstemp", side_effect=PermissionError(errno.EACCES, "Permission denied")):
            config.save(target)

        assert target.read_bytes() == text.encode()
        assert target.stat().st_ino == inode


def run_in_ascii_locale(code: str, *args: str) -> subprocess.CompletedProcess:
    """Run *code* in a Python whose default text encoding is ASCII, and return the result.

    The C locale, with locale coercion and UTF-8 mode turned off, is the one locale that
    every machine has whose default encoding is not UTF-8.
    """
    env = {**os.environ, "LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}
    return subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", code, *args], env=env, capture_output=True, text=True, check=False
    )
