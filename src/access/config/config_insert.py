# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Adding an entry for a key a configuration does not have yet.

Editing an existing key means changing a token. Adding one means producing parse tree nodes
the parser never built, which is a different problem and gets a module of its own.

Nothing here builds a node by hand. ``entry_render`` synthesises the *text* of the entry
from a neighbouring entry or from the template the parser declares, ``parse_entry_nodes``
hands that text back to Lark with the enclosing rule as the start symbol, and Lark
therefore produces the nodes -- so rule inlining, ``->`` aliases, filtered-out anonymous
terminals and ``%import`` terminal renaming all take care of themselves.

Candidates are offered in order of how idiomatic they are, and **every one is validated in
full before the tree is touched**: it must parse, and reading it back must give exactly the
requested key and a value equal and identical in type to the one asked for. That is what
makes the order a matter of style rather than of correctness, and it is what stops a value
being written in a form the grammar reads back differently -- ``Path("foo")`` would be
written as the bare word ``foo``, which a grammar with an ``identifier`` rule reads back as
a ``str``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from lark import Token, Tree
from lark.exceptions import UnexpectedInput

from access.config.entry_render import iter_entry_snippets
from access.config.grammar_contract import KEY_BLOCK, KEY_LIST, KEY_NULL, KEY_VALUE
from access.config.grammar_values import UnsupportedEntryError, identical_values
from access.config.tree_edits import parse_entry_nodes, splice_entry_nodes
from access.config.tree_navigation import entries_of, entry_insertion_index
from access.config.tree_reader import EntryRef, entry_value, read_entries

if TYPE_CHECKING:
    from access.config.entry_style import EntryStyle
    from access.config.grammar_compiled import ParseContext


def entry_category(value: Any) -> str:
    """Return the kind of entry needed to hold *value*, as an entry category name."""
    if isinstance(value, dict):
        return KEY_BLOCK
    if value is None:
        return KEY_NULL
    if isinstance(value, list):
        return KEY_LIST
    return KEY_VALUE


def entry_matches(
    refs: Mapping[str, EntryRef], keys: Sequence[str], value: Any, ctx: ParseContext, category: str | None = None
) -> bool:
    """Report whether a candidate entry, read back from its text, holds what was asked for.

    *refs* are the entries read back and *keys* the normalised key path expected: one key,
    or for a chain such as ``a%b = 1`` one per level, each a block holding the next and
    nothing else, with *value* under the innermost. *category* says what *value* does not:
    ``key_value`` for a record, which is a ``dict`` and reads back as the list of the one
    record the entry writes.
    """
    for level, key in enumerate(keys):
        if set(refs) != {key}:
            return False
        ref = refs[key]
        if level < len(keys) - 1:
            if ref.category != KEY_BLOCK:
                return False
            assert ref.block_node is not None
            refs = read_entries(ref.block_node, ctx)
    expected = category or entry_category(value)
    if ref.collected:
        # A record is compared whole, the type of each of its values included.
        return expected == KEY_VALUE and identical_values(entry_value(ref), [value])
    if ref.category != expected:
        return False
    if ref.category == KEY_BLOCK:
        # A new block starts empty; its contents are added afterwards.
        assert ref.block_node is not None
        return not entries_of(ref.block_node)
    if ref.category == KEY_NULL:
        return True
    stored = entry_value(ref)
    if ref.category == KEY_LIST:
        return len(stored) == len(value) and all(
            identical_values(item, wanted) for item, wanted in zip(stored, value, strict=True)
        )
    return identical_values(stored, value)


def iter_valid_entries(
    container_rule: str,
    ctx: ParseContext,
    raw_keys: Sequence[str],
    value: Any,
    style: EntryStyle,
    category: str,
) -> Iterator[tuple[str, list[Tree | Token], dict[str, EntryRef]]]:
    """Yield the candidate texts of an entry that read back as what was asked for.

    Each comes with the nodes it parses into, in *container_rule*, and the entries read back
    from them, most idiomatic first. *raw_keys* and *value* are as ``insert_entry`` takes
    them; *category* is the kind of entry to write.
    """
    keys = [ctx.normalise_key(key) for key in raw_keys]
    for snippet in iter_entry_snippets(
        category,
        raw_keys,
        value,
        style,
        ctx.entry_templates.get((container_rule, category)),
        ctx.info.value_rules,
    ):
        # Read the candidate in a throwaway container, so one that parses but does not mean
        # the right thing leaves no trace. A candidate can fail to parse, or parse into a
        # shape the reader rejects; either way the next one is tried.
        try:
            nodes = parse_entry_nodes(ctx.lark, container_rule, snippet)
            refs = read_entries(Tree(container_rule, list(nodes)), ctx)
        except (UnexpectedInput, ValueError, TypeError):
            continue
        if entry_matches(refs, keys, value, ctx, category):
            yield snippet, nodes, refs


def insert_entry(
    container: Tree,
    ctx: ParseContext,
    raw_keys: Sequence[str],
    value: Any,
    style: EntryStyle,
    index: int | None = None,
    category: str | None = None,
) -> EntryRef:
    """Write a new entry into *container* and return where it landed.

    *raw_keys* is the key path as the file text spells it: one key, or one per level of a
    chain such as ``a%b = 1``, in which case the reference returned is to the outermost key,
    read on its own. A candidate has to read back as the normalised form of each key. A
    ``dict`` *value* creates an empty block, which the caller fills one key at a time
    afterwards. *category* says what *value* does not: ``key_value`` makes a ``dict`` a
    record, not a block. *index* is the position among the children of *container*, or
    ``None`` for after the last entry, as ``entry_insertion_index`` finds it.

    Raises:
        ValueError: If a key is not a name the format's ``key`` rule reads back as itself,
            or *value* is a list too short for the format to express as one.
        UnsupportedEntryError: If no candidate produced the requested value.
    """
    for raw_key in raw_keys:
        if not isinstance(raw_key, str) or not ctx.accepts_key(raw_key):
            raise ValueError(f"Not a valid configuration key: {raw_key!r}")

    category = category or entry_category(value)
    if category == KEY_LIST and len(value) < 2:
        # Every supported format needs at least two values to be a list rather than a
        # scalar, and writing a scalar would put the wrong type in the dict.
        raise ValueError(f"A new list needs at least two elements: '{raw_keys[-1]}'")

    container_rule = str(container.data)
    found = next(iter_valid_entries(container_rule, ctx, raw_keys, value, style, category), None)
    if found is not None:
        _, nodes, refs = found
        splice_entry_nodes(container, nodes, entry_insertion_index(container) if index is None else index)
        return refs[ctx.normalise_key(raw_keys[0])]

    raise UnsupportedEntryError(
        f"This format cannot store {value!r} as {_spelled(raw_keys)} here: there is no way to "
        f"write a {category} in '{container_rule}' with this value "
        f"(value types this format writes: {sorted(ctx.info.value_rules)})"
    )


def _spelled(raw_keys: Sequence[str]) -> str:
    """Return a key path as a message names it: ``'a'``, or ``['a']['b']`` for a chain."""
    if len(raw_keys) == 1:
        return repr(raw_keys[0])
    return "".join(f"[{key!r}]" for key in raw_keys)
