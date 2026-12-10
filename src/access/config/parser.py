# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""The base class a configuration parser is built by extending.

One class, and the one property a format has to declare: its grammar. How its keys are
cased and how a brand-new entry should be laid out are declared where the defaults do not
fit. Everything that happens to the parsed result afterwards lives elsewhere; ``parse``
compiles the grammar, hands the text to Lark, and wraps the tree in a ``Config``.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path

from access.config.config_dict import Config
from access.config.config_store import ConfigStore
from access.config.grammar_compiled import ParseContext, compile_grammar
from access.config.grammar_contract import BLOCK_RULE, START_RULE
from access.config.tree_navigation import AddParent


class ConfigParser(ABC):
    """Lark-based configuration parser base class.

    A parser built by extending this class is for a file that can be mapped onto a Python
    dict: a series of key-value assignments, where a value is a scalar (``a=1``), a list
    (``a=1,2,3``) or a block of further assignments (``blk: b=1, c=2``).

    Subclassing means supplying a Lark grammar, and saying how keys are cased where they are
    not case-sensitive.
    The grammar has to be written against the naming contract stated in full in
    ``grammar_contract`` -- the rule names there are what lets one set of machinery read,
    edit and extend every format.

    A new entry is written as a copy of the nearest entry of its kind. For the first entry
    of a kind, which has none to copy, a parser declares the text in ``entry_templates``.

    This class is abstract to prevent instantiation, as it requires a grammar in order to
    work at all.

    Whether a key that has a value takes one of another type is the caller's to say, when
    making the parser, since it depends on what the values are for rather than on the
    format. A value of another type is written where the old one was, the rest of the line
    and its comment kept, and its values written as a new entry of the format would write
    them. An entry assigned more than once, or written with array qualifiers, skipped
    positions or a repeat count, cannot take one, and neither can a block nor a list of
    records.

    Args:
        type_changes (str): Which values of another type a key takes. ``"refuse"``, the
            default, takes none: they raise ``TypeError``. ``"shape"`` takes a list for a
            scalar and a scalar for a list, where every value is of the one type the old
            ones all are: ``'a'`` may become ``'a', 'b'``, and ``1, 2`` become ``3``.
            ``"any"`` takes a scalar or a list of any type for any other.

    Raises:
        ValueError: If *type_changes* is none of the three.
    """

    # Set by ``__init__``; a default too, for a subclass whose own does not call it.
    _type_changes: str = "refuse"

    def __init__(self, *, type_changes: str = "refuse") -> None:
        if type_changes not in ("refuse", "shape", "any"):
            raise ValueError(f"type_changes must be 'refuse', 'shape' or 'any', not {type_changes!r}")
        self._type_changes = type_changes

    @property
    @abstractmethod
    def grammar(self) -> str:
        """The grammar is a property of the parser.

        Returns:
            str: The parser grammar.
        """

    @property
    def algorithm(self) -> str:
        """The parsing algorithm Lark builds the grammar for.

        ``"earley"``, the default, takes any grammar: where a text can be read in several
        ways it tries them all, so a grammar may leave a choice to what comes later in the
        file. That makes a grammar easy to write and slow to run, by a factor that grows
        with the alternatives it leaves open.

        ``"lalr"`` reads a file in one pass, a hundred times faster on a long one, and
        takes only a grammar that settles every choice on the next token. It is for a format
        whose files run to thousands of lines, as a Fortran namelist does, and it has to be
        written for: see ``FortranNMLParser`` for what that asks of a grammar.

        Returns:
            str: ``"earley"`` or ``"lalr"``.
        """
        return "earley"

    @property
    def key_case(self) -> str:
        """The case a key is stored in.

        ``"keep"``, the default, is for a format whose keys are case-sensitive: two
        spellings of a key are two entries. The others are for a format whose own reader
        ignores case, so that two spellings are one entry, stored in the case the reader
        sees: ``"upper"`` for a Fortran namelist, ``"lower"`` for the FMS field manager.

        Returns:
            str: ``"keep"``, ``"upper"`` or ``"lower"``.
        """
        return "keep"

    @property
    def entry_templates(self) -> Mapping[tuple[str, str], str]:
        """The text of a new entry of each kind the format can write.

        Keyed by container rule name and entry category, e.g. ``("block", "key_value")``.
        The value is ordinary text with ``{key}``, ``{keys:SEP}`` and ``{value}`` markers.
        ``{key}`` is the key of a plain entry. ``{keys:SEP}`` is every key of a chain,
        parted by SEP, as the Fortran ``a%b = 1`` is written ``{keys:%} = {value}``, so one
        template serves a key path of any depth. A list template has two ``{value}``
        markers, because the text between them is the element separator, which longer lists
        repeat. A block is written empty, its contents being added afterwards.

        A new entry is first written as a copy of the nearest entry of its kind, which keeps
        its spacing, its punctuation and the notation of its values: a minimal diff matters
        more than any declared convention. A template is for the first entry of a kind,
        which has none to copy. The whitespace the line of its first key starts with is its
        own indentation, which that of the entry above replaces where the file shows one.

        Returns:
            Mapping[tuple[str, str], str]: The templates; empty by default.
        """
        return {}

    @property
    def block_rules(self) -> Sequence[str]:
        """Names of the rules that hold the contents of a block.

        Nearly always just ``"block"``. A format with more than one kind of block declares
        them all, most-addable first: the first name is the one new entries are written
        into, and a block held by any of the others has no body to write one in. A block
        written one component per line, rather than as a delimited body, is one: a key
        added to it is written by the block holding it, as a line carrying the whole key
        path.

        Returns:
            Sequence[str]: The rule names.
        """
        return (BLOCK_RULE,)

    @property
    def repeated_blocks(self) -> str:
        """What it means for a file to write the same block twice.

        ``"merge"``, the default, reads the two as one block holding the entries of both. A
        key assigned in both keeps the last value, which is what a format uses repetition to
        express when it uses it at all.

        ``"separate"`` reads them as a list of blocks, one per occurrence. A format whose
        reader scans forward and stops at the first block of the name needs this: a program
        reading the block once sees the first occurrence, one reading it twice sees each in
        turn, and neither of those is the merge. Keeping the occurrences is the only reading
        all of them can be recovered from.

        This applies only to the first of ``block_rules``. A block held by any other rule
        merges whatever the policy, because repeating one of those means something else: a
        block spelled one component per line makes ``a%b`` and ``a%c`` two writings of the
        single key ``a``, and merging them is what reads them correctly.

        Returns:
            str: ``"merge"`` or ``"separate"``.
        """
        return "merge"

    @property
    def repeated_keys(self) -> str:
        """Which entry of a key the file writes more than once is the one read.

        ``"last"``, the default, reads each entry over what the ones before it wrote, so the
        last one written wins. Where it writes fewer values than an earlier entry, or a null
        that keeps one (``null_values``), the earlier entry's values stand past it.

        ``"first"`` reads the first entry and leaves the later ones as they are, as a reader
        that looks a label up by finding its first occurrence does: ESMF's Resource Files.
        An edit then writes to the first entry, ``Config.file_order`` places the key there,
        and a block written twice is that block alone, whatever ``repeated_blocks`` says.
        The components of a chain, one block spelled over several entries, still merge.

        Either way, deleting the key deletes every entry that writes it.

        Returns:
            str: ``"last"`` or ``"first"``.
        """
        return "last"

    @property
    def null_values(self) -> str:
        """What a null value does to what an earlier entry of its key set.

        ``"replace"``, the default, reads it as the later entry, which wins: a valueless
        assignment after one with a value reads as ``None``.

        ``"keep"`` reads it as leaving the value as it was, as a Fortran namelist does:
        ``x = 1`` then ``x =`` is still ``1``, and ``v = 1, 2, 3`` then ``v = 4, , 6`` is
        ``[4, 2, 6]``. Each position is edited through the entry whose value it reads, and
        the null is left as it is. A null over nothing earlier still reads as ``None``.

        Returns:
            str: ``"replace"`` or ``"keep"``.
        """
        return "replace"

    @property
    def config_class(self) -> type[Config]:
        """The class of the configuration ``parse`` returns, and of each block in it.

        ``Config`` by default. A format with something to say about its entries that a dict
        does not, as Rose has about the ones it ignores, returns a subclass that says it.

        Returns:
            type[Config]: ``Config`` or a subclass of it.
        """
        return Config

    def parse(self, stream: str) -> Config:
        """Parse the given text.

        Args:
            stream (str): The text to parse.

        Returns:
            Config: instance of the Config class storing the parsed data.

        Raises:
            ValueError: If ``repeated_blocks`` is neither ``"merge"`` nor ``"separate"``,
                ``repeated_keys`` neither ``"last"`` nor ``"first"``, or ``null_values``
                neither ``"replace"`` nor ``"keep"``.
        """
        if self.repeated_blocks not in ("merge", "separate"):
            raise ValueError(f"repeated_blocks must be 'merge' or 'separate', not {self.repeated_blocks!r}")
        if self.repeated_keys not in ("last", "first"):
            raise ValueError(f"repeated_keys must be 'last' or 'first', not {self.repeated_keys!r}")
        if self.null_values not in ("replace", "keep"):
            raise ValueError(f"null_values must be 'replace' or 'keep', not {self.null_values!r}")
        ctx = ParseContext(
            compile_grammar(self.grammar, self.algorithm),
            self.entry_templates,
            tuple(self.block_rules),
            self.repeated_blocks,
            self.repeated_keys,
            self.null_values,
            self.key_case,
            self._type_changes,
        )

        # Parse text. Here we add a newline character to simplify the writting of the
        # grammars, as otherwise one would have to explicitly take into account the case
        # where the text does no end with a newline. The start symbol has to be named
        # explicitly, because the parser has more than one.
        tree = ctx.lark.parse(stream + "\n", start=START_RULE)

        AddParent().visit(tree)
        return self.config_class(ConfigStore(tree, ctx))

    def load(self, path: str | os.PathLike[str]) -> Config:
        """Read the file at *path* and parse its text.

        The file is read as UTF-8, and its line endings are kept as they are, so that a file
        with Windows line endings is written back with them.

        Args:
            path (str | os.PathLike[str]): The file to read.

        Returns:
            Config: The configuration, as ``parse`` returns it for the text of the file.

        Raises:
            OSError: If the file cannot be read. Any error ``parse`` raises for its text is
                raised as it is, with a note naming the file.
        """
        with Path(path).open(encoding="utf-8", newline="") as stream:
            text = stream.read()
        try:
            return self.parse(text)
        except Exception as error:
            error.add_note(f"while reading {path}")
            raise
