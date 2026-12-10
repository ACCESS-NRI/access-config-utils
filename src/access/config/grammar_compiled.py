# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Turning grammar text into the artefacts the rest of the package works with.

Compiling a grammar costs far more than parsing a file with it, and the same artefacts are
needed again on every key addition, so ``compile_grammar`` builds them once and caches them:
the ``Lark`` parser, the ``Reconstructor`` that writes a tree back out, and the
``GrammarInfo`` views. A ``Lark`` instance exposes its compiled rules as a flat list, which
answers none of the questions the rest of the package actually asks -- is this rule a plain
repetition, which value types does the format have -- so ``GrammarInfo`` indexes the list
once and answers both. It is held on an instance rather than in a module-level cache so
that it dies with the compiled grammar it describes.

The ``Reconstructor`` is lark's, but for one thing. Lark writes a blank between two word
characters, which would otherwise be written as one word. This one also writes a blank
before a token whose terminal would refuse the text before it, as the Fortran key looks
behind it and refuses a value ending in a quote or a point: an edit can leave a key there,
one added after the last value of a group that closes on its line or one after an entry
deleted. A file as parsed is written back as it was, since each of its tokens was lexed
where it stands.

``ParseContext`` pairs those artefacts with the settings the parser class declares -- how
keys are cased, hand-written entry templates. It is what a parsed configuration carries
around so that it can still edit itself long after ``parse`` returned.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from lark import Lark, Token, Tree
from lark.exceptions import ConfigurationError, UnexpectedInput
from lark.grammar import Rule
from lark.reconstruct import Reconstructor

from access.config.grammar_contract import BLOCK_RULE, KEY_BLOCK, KEY_RULE, START_RULE
from access.config.grammar_values import VALUE_TYPE_HANDLER_REGISTRY

OPTIONAL_START_RULES: tuple[str, ...] = (BLOCK_RULE, KEY_RULE)
"""Rules made start symbols as well, when the grammar defines them under those names.

Text is handed back to Lark rather than turned into nodes by hand wherever nodes are needed,
and the start symbol says what the text has to be valid as: a block for a new entry, a key
for the name a new entry is written under. A rule reached only through an alias is not
included, since Lark resolves start symbols against rule names.
"""

GRAMMAR_DIR: Path = Path(__file__).parent
"""Directory holding ``config.lark``, the shared grammar every format grammar imports from.

Exported so that a test or a doctest building a parser by hand resolves an ``%import``
the same way the package does, rather than hardcoding the path.
"""


@dataclass(eq=False)
class GrammarInfo:
    """Pre-computed views over a compiled grammar.

    Compared and hashed by identity, so that a caller wanting to memoise something else per
    grammar can key it on the instance.

    Args:
        rules_by_origin (Mapping[str, Sequence[Rule]]): Compiled rules, grouped by the name
            of the rule they define.
        value_rules (frozenset[str]): The value-type rules the grammar has: the names in
            ``VALUE_TYPE_HANDLER_REGISTRY`` that some rule uses.
        blocks_run_on (bool): Whether a block of this format has nothing to close it, so
            that it runs on to whatever follows it, as a Rose section runs until the next
            header. ``ConfigStore`` then keeps the order of such a container: an entry that
            is not a block goes above the first block, and a block after every line that
            may not follow one. Read off the grammar rather than the tree, because Lark
            filters a closing literal out of the tree. It is a ``key_block`` alternative
            whose last symbol is ``block``, so a block reached through an inlined rule, as
            ``_body: line_end block``, is not seen, and a ``block`` rule holding its own
            closing literal is taken to run on. No shipped grammar is either.

    ``is_repetition_rule`` says whether a rule is a plain repetition, which is what tells a
    container that may be empty from one that may not.
    """

    rules_by_origin: Mapping[str, Sequence[Rule]]
    value_rules: frozenset[str]
    blocks_run_on: bool

    @classmethod
    def from_lark(cls, lark: Lark) -> GrammarInfo:
        """Build the views for a compiled Lark instance."""
        rules_by_origin: dict[str, list[Rule]] = {}
        used: set[str] = set()
        for rule in lark.rules:
            rules_by_origin.setdefault(str(rule.origin.name), []).append(rule)
            used.update(str(symbol.name) for symbol in rule.expansion)
        blocks_run_on = any(
            (rule.alias or rule.origin.name) == KEY_BLOCK and str(rule.expansion[-1].name) == BLOCK_RULE
            for rule in lark.rules
        )
        return cls(rules_by_origin, frozenset(used & VALUE_TYPE_HANDLER_REGISTRY.keys()), blocks_run_on)

    def is_repetition_rule(self, name: str) -> bool:
        """Report whether a rule is a plain repetition of something, such as ``a: b*``.

        Two adjacent nodes of such a rule can be merged into one holding both sets of
        children, because the rule accepts any number of them. That is what lets the text
        either side of a deleted entry be rejoined -- see ``merge_adjacent_repetitions``.

        Recognised by shape: every alternative is either empty or the single repetition
        helper rule Lark generates for this rule, as ``random_text: (/.+/|NEWLINE)*``
        compiles to ``random_text: __random_text_star_5 |``.
        """
        rules = self.rules_by_origin.get(name)
        if not rules:
            return False
        prefixes = (f"__{name}_star_", f"__{name}_plus_")
        for rule in rules:
            if not rule.expansion:
                continue
            if len(rule.expansion) != 1 or rule.expansion[0].is_term:
                return False
            if not str(rule.expansion[0].name).startswith(prefixes):
                return False
        return True


@dataclass(frozen=True)
class CompiledGrammar:
    """A compiled grammar and the artefacts derived from it.

    Args:
        lark (Lark): The compiled parser.
        reconstructor (Reconstructor): Writes a parse tree back out as text.
        info (GrammarInfo): Views over the grammar, used to synthesise new entries.
    """

    lark: Lark
    reconstructor: Reconstructor
    info: GrammarInfo


class _Reconstructor(Reconstructor):
    """A ``Reconstructor`` writing a blank before a token its terminal would not lex there.

    A token is matched as its terminal would match it after the item written before it.
    """

    def __init__(self, lark: Lark) -> None:
        super().__init__(lark)
        self._patterns = {terminal.name: re.compile(terminal.pattern.to_regexp()) for terminal in lark.terminals}

    def reconstruct(
        self,
        tree: Tree,
        postproc: Callable[[Iterable[str]], Iterable[str]] | None = None,
        insert_spaces: bool = True,
    ) -> str:
        """Write *tree* out as lark does, and set apart a token that would not lex there."""
        return super().reconstruct(
            tree, lambda items: self._set_apart(postproc(items) if postproc else items), insert_spaces
        )

    def _set_apart(self, items: Iterable[str]) -> Iterator[str]:
        """Yield *items*, and a blank before a token refused after the item before it."""
        before = ""
        for item in items:
            pattern = self._patterns[item.type] if isinstance(item, Token) else None
            if pattern and pattern.fullmatch(item) and not pattern.fullmatch(before + item, len(before)):
                yield " "
            yield item
            before = item


# How each ``ParseContext.key_case`` writes a key as the dict key.
_KEY_CASES: dict[str, Callable[[str], str]] = {"keep": lambda key: key, "upper": str.upper, "lower": str.lower}


@dataclass(frozen=True)
class ParseContext:
    """Everything a parsed configuration needs in order to edit itself, beyond its tree.

    Args:
        grammar (CompiledGrammar): The compiled grammar and its derived artefacts.
        entry_templates (Mapping[tuple[str, str], str]): The text of a new entry, keyed by
            container rule name and entry category. Used where the file has no entry of the
            kind to copy.
        block_rules (tuple[str, ...]): Names of the rules holding block contents, the one
            new entries are written into first.
        repeated_blocks (str): What a file writing the same block twice means, ``"merge"``
            or ``"separate"``. Applies only to the first of *block_rules*; see
            ``ConfigParser.repeated_blocks``.
        repeated_keys (str): Which entry of a key written more than once is read,
            ``"last"`` or ``"first"``; see ``ConfigParser.repeated_keys``.
        null_values (str): What a null value does to what an earlier entry of its key
            set, ``"replace"`` or ``"keep"``; see ``ConfigParser.null_values``.
        key_case (str): The case keys are stored in: ``"keep"``, ``"upper"`` or
            ``"lower"``; see ``ConfigParser.key_case``.
        type_changes (str): Which values of another type an entry takes, written where it
            stands: ``"refuse"``, ``"shape"`` or ``"any"``; see ``ConfigParser``.
    """

    grammar: CompiledGrammar
    entry_templates: Mapping[tuple[str, str], str]
    block_rules: tuple[str, ...] = (BLOCK_RULE,)
    repeated_blocks: str = "merge"
    repeated_keys: str = "last"
    null_values: str = "replace"
    key_case: str = "keep"
    type_changes: str = "refuse"

    @property
    def lark(self) -> Lark:
        """Lark: The compiled parser."""
        return self.grammar.lark

    @property
    def reconstructor(self) -> Reconstructor:
        """Reconstructor: The reconstructor for this grammar."""
        return self.grammar.reconstructor

    @property
    def info(self) -> GrammarInfo:
        """GrammarInfo: Grammar views used to synthesise new entries."""
        return self.grammar.info

    def accepts_key(self, text: str) -> bool:
        """Report whether *text* is a name this format can write a key under.

        Asked of the grammar's own ``key`` rule, so a format whose names may hold a hyphen
        or a slash accepts them, and one restricted to identifiers refuses everything else.
        The name has to be the whole text, as a single token: a grammar ignoring whitespace
        would otherwise accept ``" a"`` and write ``a``.
        """
        try:
            tree = self.lark.parse(text, start=KEY_RULE)
        except (UnexpectedInput, ConfigurationError):
            return False
        children = tree.children
        return len(children) == 1 and isinstance(children[0], Token) and str(children[0]) == text

    def normalise_key(self, key: str) -> str:
        """Return the form of *key* used as the dict key.

        A case-insensitive format stores its keys in one case, so that two spellings of one
        key are the same entry. The spelling the caller used is kept only for the file text
        of a brand-new entry.
        """
        return _KEY_CASES[self.key_case](key)


@functools.cache
def compile_grammar(grammar: str, algorithm: str = "earley") -> CompiledGrammar:
    """Compile a grammar, or return the result already compiled for the same text.

    The result is cached on the text rather than on the parser class, because
    ``ConfigParser.grammar`` is a property and so could differ between instances of one
    class, and because parsers sharing a grammar should share the compiled result.
    Concurrent first use may compile twice and discard one result, which is wasteful but
    harmless. ``compile_grammar.cache_clear()`` forgets every result.

    *algorithm* is the parsing algorithm Lark builds, ``"earley"`` or ``"lalr"``: see
    ``ConfigParser.algorithm``. It is part of what the result is cached on, and the cache
    goes by the arguments as they are written, so a grammar compiled with and without the
    default spelled out is compiled twice.

    The parser is built with ``"block"`` as an additional start symbol, so the text of an
    entry can be parsed in the context it will live in. That is only possible when the
    grammar has such a rule, so its presence is probed first; a format without blocks
    keeps a single start symbol.

    Because the result has more than one start symbol, **every** ``parse()`` call on it must
    name one explicitly, or Lark raises ``ConfigurationError``.
    """
    lark = _build(grammar, [START_RULE], algorithm)
    defined = {str(rule.origin.name) for rule in lark.rules}
    extra = [name for name in OPTIONAL_START_RULES if name in defined]
    if extra:
        lark = _build(grammar, [START_RULE, *extra], algorithm)
    return CompiledGrammar(lark, _Reconstructor(lark), GrammarInfo.from_lark(lark))


def _build(grammar: str, start: list[str], algorithm: str) -> Lark:
    """Build a Lark parser for a grammar with the given start symbols and algorithm."""
    return Lark(grammar, import_paths=[GRAMMAR_DIR], maybe_placeholders=False, start=start, parser=algorithm)
