# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Rewriting an entry where it stands: a list of another length, a value where none was, a
value of another type.

Writing an element of a list changes one token, but a list that grows or shrinks needs
values, and the text between them, that the file does not have. As with adding a key, the
new text is made rather than the nodes: the line holding the entry is written out with a
marker in place of each value, ``list_layout`` lays the new list out around them, and each
candidate is parsed back with the container's rule as the start symbol.

A candidate is used only if the entry it parses into reads back as exactly the list asked
for, and if putting the new entry's children into the old line reproduces the candidate's
text. The second check is what keeps the rest of the line as it was: a trailing separator,
say, may parse as part of the line rather than of the entry, and then the entry alone does
not carry it.

The entry keeps its node, so the references to it, and to any other entry sharing its
line, stay good.

A valueless entry given a value (``fill_entry``) is rewritten the same way. Its line is kept
as it is, comments included, and the value goes after the punctuation that follows the key,
parted from it as a new entry of the format parts them.

So is an entry given a value of another type (``retype_entry``), a list for a scalar or the
reverse included. The line is kept up to its first value and from its last, and what lies
between is the values of a new entry of the format for the key: the format's own way of
writing them, which nothing in the old values could show.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from lark import Token, Tree
from lark.exceptions import UnexpectedInput

from access.config.config_insert import entry_matches, iter_valid_entries
from access.config.grammar_contract import KEY_LIST, KEY_VALUE, REPEAT_RULE
from access.config.grammar_values import (
    VALUE_TYPE_HANDLER_REGISTRY,
    UnsupportedEntryError,
    select_value_rule,
)
from access.config.list_layout import VALUE_MARKER, ListText, layout_candidates
from access.config.tree_edits import (
    blank_comments,
    parse_entry_nodes,
    replace_entry_contents,
    rewrite_key,
    rewritten_text,
)
from access.config.tree_navigation import is_value_node, key_token, locate_entry, node_at
from access.config.tree_reader import entry_value, read_entries

if TYPE_CHECKING:
    from access.config.entry_style import EntryStyle
    from access.config.grammar_compiled import ParseContext
    from access.config.tree_reader import EntryRef


def resize_entry(
    ref: EntryRef, ctx: ParseContext, key: str, values: Sequence[Any], origins: Sequence[int | None]
) -> EntryRef:
    """Write a list of a different length into the entry *ref* names, where it stands.

    *ref* is a ``key_list`` entry, and the reference returned has the value nodes of the
    rewritten entry. *key* is the normalised key a candidate has to read back as. *origins*
    gives, for each value, the position of the old element it stands in for, in increasing
    order, or ``None`` for a new one.

    Raises:
        ValueError: If fewer than two values are asked for, or the entry's values are not
            written one per node in a single entry.
        TypeError: If a value standing in for an old element is of another type, or a new
            value is not of the type every old element has, when they all have one.
        UnsupportedEntryError: If a new value has no type the format can write here, or no
            layout of the list reads back as the values asked for.
    """
    if len(values) < 2:
        raise ValueError(f"A list needs at least two elements: '{key}'")
    entry = _resizable_entry(ref, key, "the length")
    container, line, path = locate_entry(entry, ctx.lark.options.start)
    text = ListText.from_marked(
        _marked_text(ctx, container, line, path, blank=False),
        _marked_text(ctx, container, line, path, blank=True),
        len(ref.value_nodes),
    )
    value_texts = _value_texts(ref, ctx, key, values, origins)
    for candidate in layout_candidates(text, value_texts, origins):
        fresh = _read_candidate(ctx, container, line, path, candidate, key, list(values))
        if fresh is not None:
            replace_entry_contents(entry, fresh)
            return replace(ref, value_nodes=tuple(child for child in entry.children if is_value_node(child)))
    raise UnsupportedEntryError(f"No layout of '{key}' with {len(values)} elements reads back as the list requested")


def _resizable_entry(ref: EntryRef, key: str, change: str) -> Tree:
    """Return the entry node writing *ref*'s values one per node, or raise ValueError.

    *change* names what cannot be changed otherwise, for the message.
    """
    reason = None
    if len(ref.entry_nodes) != 1:
        reason = "the file assigns it more than once"
    elif ref.values is not None:
        reason = "its values are placed by array qualifiers"
    elif any(node is None for node in ref.value_nodes):
        reason = "it leaves positions unset"
    elif any(node.data == REPEAT_RULE for node in ref.value_nodes if node is not None):
        reason = "it is written with a repeat count"
    if reason is not None:
        raise ValueError(f"Cannot change {change} of '{key}': {reason}; delete it and assign it again")
    return ref.entry_nodes[0]


def _marked_text(ctx: ParseContext, container: Tree, line: Tree, path: Sequence[int], *, blank: bool) -> str:
    """Write out a copy of *line* with a marker in place of each value of its entry.

    With *blank*, every comment is written as nothing, so that the text between the values
    can be copied without copying someone else's comment.
    """
    marked = copy.deepcopy(line)
    entry = node_at(marked, path)
    for index, node in enumerate(child for child in entry.children if is_value_node(child)):
        token = node.children[0]
        assert isinstance(token, Token)
        node.children[0] = token.update(value=VALUE_MARKER.format(index))
    if blank:
        blank_comments(marked)
    return ctx.reconstructor.reconstruct(Tree(container.data, [marked]))


def _value_texts(
    ref: EntryRef, ctx: ParseContext, key: str, values: Sequence[Any], origins: Sequence[int | None]
) -> list[str]:
    """Return the token text to write each new value with.

    A value that stays keeps its token if unchanged, else is written in its old notation.
    A new one takes the notation of its nearest old neighbour, else the format's own, and
    keeps a list of one type of one type: only a list of mixed types, such as a Fortran
    derived type assigned as a list of its components, takes a new value of any type.
    """
    types = {type(value) for value in entry_value(ref)}
    shared = types.pop() if len(types) == 1 else None
    texts = []
    for index, (value, origin) in enumerate(zip(values, origins, strict=True)):
        if origin is not None:
            node = ref.value_nodes[origin]
            assert node is not None
            texts.append(rewritten_text(node, value))
            continue
        if shared is not None and type(value) is not shared:
            raise TypeError(
                f"Trying to add a {type(value).__name__} to '{key}', whose elements are all of type {shared.__name__}"
            )
        # Copy a neighbour's notation, so a list of quoted strings gains quoted strings.
        neighbour = _nearest_old(origins, index)
        if neighbour is not None:
            node = ref.value_nodes[neighbour]
            assert node is not None
            handler = VALUE_TYPE_HANDLER_REGISTRY[str(node.data)]
            if handler.type_check(value):
                texts.append(handler.to_token(value, str(node.children[0])))
                continue
        rule = select_value_rule(value, ctx.info.value_rules)
        if rule is None:
            raise UnsupportedEntryError(f"This format cannot store {value!r} in the list '{key}'")
        texts.append(VALUE_TYPE_HANDLER_REGISTRY[rule].to_new_token(value))
    return texts


def _nearest_old(origins: Sequence[int | None], index: int) -> int | None:
    """Return the old position of the nearest value that stays, searching backwards first.

    The result is ``None`` when no value stays at all.
    """
    before = (origins[at] for at in range(index - 1, -1, -1))
    after = (origins[at] for at in range(index + 1, len(origins)))
    return next((origin for origin in (*before, *after) if origin is not None), None)


def _read_candidate(
    ctx: ParseContext,
    container: Tree,
    line: Tree,
    path: Sequence[int],
    candidate: str,
    key: str,
    value: Any,
) -> Tree | None:
    """Return the entry a candidate text parses into, if it is the one asked for.

    The result is ``None`` if the candidate does not parse, reads back as something else, or
    changes the line outside the entry.
    """
    try:
        nodes = parse_entry_nodes(ctx.lark, str(container.data), candidate)
        if len(nodes) != 1 or not isinstance(nodes[0], Tree):
            return None
        fresh = node_at(nodes[0], path)
        refs = read_entries(Tree(container.data, [fresh]), ctx)
    except (UnexpectedInput, IndexError, ValueError, TypeError):
        return None
    if not entry_matches(refs, (key,), value, ctx):
        return None
    probe = copy.deepcopy(line)
    target = node_at(probe, path)
    target.children = copy.deepcopy(fresh.children)
    target.data = fresh.data
    if ctx.reconstructor.reconstruct(Tree(container.data, [probe])) != candidate:
        return None
    return fresh


# Stands for the key of an entry in the text of its line, to find where the key is written.
_KEY_MARKER = "\x00K\x00"


def fill_entry(ref: EntryRef, ctx: ParseContext, key: str, value: Any, style: EntryStyle) -> EntryRef:
    """Write the scalar *value* into the valueless entry *ref* names, where it stands.

    *ref* is a ``key_null`` entry, and the reference returned is to the ``key_value`` entry
    it has become. *key* is the normalised key a candidate has to read back as, and *style*
    how the entries around it are written, which a new entry would copy.

    Raises:
        ValueError: If the file assigns the key more than once.
        UnsupportedEntryError: If the format has no way to write the value there.
    """
    if len(ref.entry_nodes) != 1:
        raise ValueError(
            f"Cannot give '{key}' a value: the file assigns it more than once; delete it and assign it again"
        )
    entry = ref.entry_nodes[0]
    container, line, path = locate_entry(entry, ctx.lark.options.start)
    raw_key = str(key_token(entry))
    marked = copy.deepcopy(line)
    rewrite_key(node_at(marked, path), _KEY_MARKER)
    head, _, rest = ctx.reconstructor.reconstruct(Tree(container.data, [marked])).partition(_KEY_MARKER)

    # A new entry for the key shows how the format writes the value, and what it puts
    # between a key and its value. Only that is taken from it: the line stays the entry's.
    for snippet, _, refs in iter_valid_entries(str(container.data), ctx, [raw_key], value, style, KEY_VALUE):
        node = refs[key].value_nodes[0]
        assert node is not None
        value_text = str(node.children[0])
        between = snippet[snippet.find(raw_key) + len(raw_key) : snippet.rfind(value_text)]
        for candidate in _filled_texts(head + raw_key, rest, between, value_text):
            fresh = _read_candidate(ctx, container, line, path, candidate, key, value)
            if fresh is not None:
                replace_entry_contents(entry, fresh)
                values = tuple(child for child in entry.children if is_value_node(child))
                return replace(ref, category=KEY_VALUE, value_nodes=values)
    raise UnsupportedEntryError(
        f"This format cannot write {value!r} into the valueless '{key}' where it stands; delete it and assign it again"
    )


def _filled_texts(head: str, rest: str, between: str, value_text: str) -> list[str]:
    """Return the ways to write a value into the line of a valueless entry, best first.

    *head* is the line up to the end of its key, *rest* what follows, and *between* what a
    new entry puts between a key and its value. ``[]`` if *rest* lacks that punctuation.
    """
    mark = between.strip()
    cut = rest.find(mark) + len(mark)
    if not mark or rest[:cut].strip() != mark:
        return []
    filled = head + rest[:cut] + between[len(between.rstrip()) :] + value_text
    tail = rest[cut:]
    # Blanks that ran to the end of the line are dropped where the grammar lets them go, and
    # kept after the value where it does not; a comment or another entry stays as it was.
    trimmed = tail.lstrip(" \t")
    if trimmed == tail or trimmed[:1] not in ("", "\r", "\n"):
        return [filled + tail]
    return [filled + trimmed, filled + tail]


def retype_entry(ref: EntryRef, ctx: ParseContext, key: str, value: Any, style: EntryStyle) -> EntryRef:
    """Write *value*, of another type than *ref*'s, into its entry, where it stands.

    A scalar may become a list and a list a scalar. *ref* is a ``key_value`` or ``key_list``
    entry, and the reference returned has the category and value nodes of the rewritten one.
    *key* is the normalised key a candidate has to read back as, and *style* how the entries
    around it are written, which a new entry would copy.

    Raises:
        ValueError: If a list of fewer than two values is asked for, or the entry's values
            are not written one per node in a single entry, on a single line.
        UnsupportedEntryError: If the format has no way to write the value there.
    """
    if isinstance(value, list) and len(value) < 2:
        raise ValueError(f"A list needs at least two elements: '{key}'")
    entry = _resizable_entry(ref, key, "the type")
    container, line, path = locate_entry(entry, ctx.lark.options.start)
    raw_key = str(key_token(entry))
    marked = _marked_text(ctx, container, line, path, blank=False)
    head = marked.partition(VALUE_MARKER.format(0))[0]
    tail = marked.rpartition(VALUE_MARKER.format(len(ref.value_nodes) - 1))[2]
    if "\n" in marked[len(head) : len(marked) - len(tail)]:
        # The line breaks between the values, and the comments they end, are not values.
        raise ValueError(
            f"Cannot change the type of '{key}': its values are written over several lines; "
            "delete it and assign it again"
        )

    # A new entry for the key shows how the format writes the values, and what it puts
    # between them. Only that is taken from it: the rest of the line stays the entry's.
    category = KEY_LIST if isinstance(value, list) else KEY_VALUE
    values = value if isinstance(value, list) else [value]
    first = ref.value_nodes[0]
    assert first is not None
    for snippet, _, refs in iter_valid_entries(str(container.data), ctx, [raw_key], value, style, category):
        candidate = head + _values_text(snippet, raw_key, refs[key], values, first) + tail
        fresh = _read_candidate(ctx, container, line, path, candidate, key, value)
        if fresh is not None:
            replace_entry_contents(entry, fresh)
            values = tuple(child for child in entry.children if is_value_node(child))
            return replace(ref, category=category, value_nodes=values)
    raise UnsupportedEntryError(
        f"This format cannot write {value!r} into '{key}' where it stands; delete it and assign it again"
    )


def _values_text(snippet: str, raw_key: str, fresh: EntryRef, values: list[Any], old: Tree) -> str:
    """Return the text of the new entry *snippet* from its first value to its last.

    A value the rule of *old*, the first value it replaces, can write is written by that
    rule: in the notation of *old* if it is of its type, as a new value of the rule if not.
    """
    handler = VALUE_TYPE_HANDLER_REGISTRY[str(old.data)]
    old_text = str(old.children[0])
    old_type = type(handler.from_token(old_text))
    pieces: list[str] = []
    end = snippet.find(raw_key) + len(raw_key)
    for node, value in zip(fresh.value_nodes, values, strict=True):
        assert node is not None
        token = str(node.children[0])
        start = snippet.index(token, end)
        if pieces:
            pieces.append(snippet[end:start])
        if not handler.type_check(value):
            pieces.append(token)
        elif type(value) is old_type:
            pieces.append(handler.to_token(value, old_text))
        else:
            pieces.append(handler.to_new_token(value))
        end = start + len(token)
    return "".join(pieces)
