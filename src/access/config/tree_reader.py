# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Reading a parse tree into the entries it holds, and the nodes those entries live in.

This is the one place that turns a tree into data. It walks a container rule node and, for
every entry directly below it, records an ``EntryRef``: which category the entry is, the
node the whole entry hangs from, and the nodes holding its values. Everything an edit needs
to find later is in there, so nothing downstream has to search the tree again.

The reader deliberately stops at data. It does **not** build the dict that will hold the
values -- ``entry_value`` turns a reference into a Python value, and wrapping a list or a
block in something dict-like is the job of the layer that owns the dict. Keeping that out of
here is what lets the tree layer sit below the data layer rather than beside it.

Every rule name looked for here -- the four entry categories, ``key``, ``block`` -- comes
from ``grammar_contract``, which states in full what a grammar has to provide and why. The
shapes relied on follow from it: a key rule node has a ``key`` child whose first child is
the ``Token`` holding the key text, and a value-type rule node has a single ``Token`` child
holding the value.

An indexed assignment writes part of an array, so ``v(1) = 1`` and ``v(2) = 2`` are two
entries making up one two-element ``v``, and a position left unwritten reads as null. An
unqualified assignment joins the array too when the key was written with indices, or when it
leaves part of an earlier entry standing: a format may write from the first position and
leave the rest, so ``v = 1, 2`` then ``v = 3`` is ``[3, 2]``, not the scalar ``3``. Where a
null keeps a value (``ConfigParser.null_values``), as in Fortran, a null leaves its position
standing too, backed by the node whose value it reads: ``v = 1, 2, 3`` then ``v = 4, , 6``
is ``[4, 2, 6]``. An entry of nothing but nulls, no more of them than the key holds values,
leaves the key as it was, a scalar included: ``x = 1`` then ``x =`` is ``1``. Otherwise a
later entry at least as long covers every position, and simply wins. A qualifier this does
not model, a multidimensional one, stays in the key, so that ``v(1,1)`` and ``v(3,3)`` are
not read as one.

A format may read the first entry of a key instead (``ConfigParser.repeated_keys``), as ESMF
looks a label up. Then none of this overlaying happens: the first entry is what the key
reads, and a later one is listed only so that deleting the key deletes it too. The
components of a chain, one block spelled over several entries, are still read together.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from lark import Tree
from lark.visitors import Interpreter

from access.config.grammar_contract import (
    ELIDED_RULE,
    INDEX_RULE,
    KEY_BLOCK,
    KEY_LIST,
    KEY_NULL,
    KEY_VALUE,
)
from access.config.grammar_values import VALUE_TYPE_HANDLER_REGISTRY
from access.config.tree_navigation import (
    flatten_slots,
    index_positions,
    is_value_node,
    key_token,
    node_values,
    place_indexed,
)

if TYPE_CHECKING:
    from access.config.grammar_compiled import ParseContext


@dataclass(frozen=True)
class EntryRef:
    """Where in the parse tree one key's entry lives.

    An entry is edited by mutating the nodes named here, so a reference has to survive as
    long as the configuration does. It stays valid across edits to *other* keys, because
    inserting or removing an entry never rebuilds the nodes of its neighbours.

    Args:
        category (str): One of ``ENTRY_CATEGORIES``, saying which shape this entry has.
        entry_nodes (tuple[Tree, ...]): Every node that wrote this key, in the order the
            file has them. Usually one. A file may assign a key more than once, and the
            configuration reads the last assignment over what it leaves of the earlier ones,
            or the first where the format reads that (``ConfigParser.repeated_keys``) --
            but *all* of them have to go when the key is deleted, or it comes back the next
            time the file is read.
        value_nodes (tuple[Tree | None, ...]): The node backing each of the entry's values,
            in order. One for ``key_value``, one per element for ``key_list``, none for
            ``key_block`` and ``key_null``. A repeat node appears once per element it
            covers. ``None`` marks an array position no entry wrote a value to, or one left
            empty between two separators (``x = 1, , 3``) with no earlier value to keep: it
            has no node to write through. A position a null repeat covers is backed by the
            repeat, even where it keeps no earlier value and so reads as ``None``.
        block_nodes (tuple[Tree, ...]): The ``block`` nodes holding the entry's contents,
            for a ``key_block``; empty otherwise. More than one when the file writes the
            block several times and the format reads those as separate records rather than
            merging them -- see ``ConfigParser.repeated_blocks``. ``block_node`` reads the
            first, for the callers that only ever have one.
        addable (bool): Whether a new entry can be spliced into a block node. False for a
            block merged from several in the file, whose node is not itself in the parse
            tree, and for one held by a rule that is not a Lark start symbol.
        values (tuple[Any, ...] | None): The values, for an array gathered from several
            entries; ``None`` for every other entry, whose values are read straight off
            *value_nodes*.

            Only a gathered array needs them stated. Everywhere else a node and an element
            correspond closely enough to derive one from the other -- a repeat node stands
            for the run of equal elements that follows it. Once positions come from
            several entries that is no longer true: the same repeat can back positions 1
            and 3 with something else at 2, and reading it at each would multiply its
            values.
        collected (bool): Whether the entry is a list of records, each written by an entry
            of its own: a ``key_list`` whose ``entry_nodes`` and ``value_nodes`` correspond
            one for one, in the order the file has them. See ``ValueTypeHandler.collects``.
    """

    category: str
    entry_nodes: tuple[Tree, ...]
    value_nodes: tuple[Tree | None, ...] = ()
    block_nodes: tuple[Tree, ...] = ()
    addable: bool = True
    values: tuple[Any, ...] | None = None
    collected: bool = False

    @property
    def block_node(self) -> Tree | None:
        """Tree | None: The first block node, or ``None`` if this is not a ``key_block``."""
        return self.block_nodes[0] if self.block_nodes else None


def entry_value(ref: EntryRef) -> Any:
    """Return the Python value an entry holds: a scalar, a list, or ``None`` if valueless.

    A ``key_block`` has no value of its own: its contents are the entries of ``block_node``,
    which the caller reads separately and wraps in whatever it uses for a nested
    configuration. Ask this only about the other three categories.
    """
    if ref.category == KEY_NULL:
        return None
    if ref.values is not None:
        return list(ref.values)
    values = element_values(ref.value_nodes)
    return values if ref.category == KEY_LIST else values[0]


def element_values(nodes: Sequence[Tree | None]) -> list[Any]:
    """Return one value per element, from the node backing each.

    Nodes and elements do not correspond one for one: a repeat appears once per element it
    covers, so reading it once per appearance would multiply its values; and an array
    position no entry wrote has no node at all, which is a ``None`` value.
    """
    values: list[Any] = []
    for index, node in enumerate(nodes):
        if node is None:
            values.append(None)
        elif index == 0 or node is not nodes[index - 1]:
            values.extend(node_values(node))
    return values


def read_entries(container: Tree, ctx: ParseContext) -> dict[str, EntryRef]:
    """Read the entries a container holds, in the order written, as a reference per key.

    The container is the parse tree root, a ``block`` node, or a throwaway node wrapping
    candidate entry text. Keys are normalised as *ctx* says this format does.

    Raises:
        ValueError: If an entry node holds no ``key`` rule, or the wrong number of values
            for its category.
        TypeError: If a ``key`` rule node does not begin with a ``Token``.
    """
    return EntryReader(ctx).read(container)


class EntryReader(Interpreter):
    """Lark interpreter collecting an ``EntryRef`` per entry of a container.

    A Lark ``Transformer`` would be the usual choice, but it replaces rule nodes with
    transformed values, destroying the original tree. Using an ``Interpreter`` instead keeps
    references to the original rule nodes so that they can be mutated later to support
    round-trip editing. The ``Interpreter`` also skips visiting child rule nodes
    automatically, so each callback handles an entire entry subtree in one call -- which is
    also what stops the reader descending into a nested block, whose entries belong to that
    block and are read separately when it is opened.

    The callbacks have to be named after the entry categories, because that is how Lark
    dispatches; a test pins the two lists together.

    Args:
        ctx (ParseContext): Supplies the key normalisation this format uses.
    """

    _refs: dict[str, EntryRef]  # References collected while traversing the tree.
    _ctx: ParseContext  # Compiled grammar and per-parser settings.
    # Value and backing node by array position, for the keys written with a qualifier.
    _slots: dict[str, dict[int, tuple[Any, Tree | None]]]

    def __init__(self, ctx: ParseContext) -> None:
        self._ctx = ctx
        super().__init__()

    def read(self, container: Tree) -> dict[str, EntryRef]:
        """Visit a container and return the references to its entries, by normalised key."""
        self._refs = {}
        self._slots = {}
        self.visit(container)
        return self._refs

    def _record(self, key: str, ref: EntryRef, *, chain: bool = False) -> None:
        """Store *ref* for *key*, keeping the entry nodes of any earlier assignment.

        The later assignment's category and value nodes are what the configuration reports,
        or the first's where the format reads that (``ConfigParser.repeated_keys``), unless
        *chain* says that *ref* is one more part of a chain. All entries stay listed.
        """
        previous = self._refs.get(key)
        if previous is not None:
            read = previous if self._ctx.repeated_keys == "first" and not chain else ref
            ref = replace(read, entry_nodes=previous.entry_nodes + ref.entry_nodes)
        self._refs[key] = ref

    def _refuse_records(self, key: str) -> None:
        """Refuse an entry for a key the file has written records for.

        Raises ``ValueError``, since taking the entry as the key's value would drop the
        records, and as one more record would make it something it is not.
        """
        previous = self._refs.get(key)
        if previous is not None and previous.collected:
            raise ValueError(f"'{key}' is written both as records and otherwise")

    def _collect(self, key: str, tree: Tree, node: Tree) -> None:
        """Add a record to the list of them a key holds, in the order the file has them.

        Raises ``ValueError`` if *key* was written as something other than records before.
        """
        previous = self._refs.get(key)
        if previous is None:
            self._refs[key] = EntryRef(KEY_LIST, (tree,), (node,), collected=True)
        elif previous.collected:
            entries, nodes = (*previous.entry_nodes, tree), (*previous.value_nodes, node)
            self._refs[key] = replace(previous, entry_nodes=entries, value_nodes=nodes)
        else:
            raise ValueError(f"'{key}' is written both as records and otherwise")

    @staticmethod
    def _index_node(tree: Tree) -> Tree | None:
        """Return the array qualifier of an entry, if it has one."""
        return next((child for child in tree.children if isinstance(child, Tree) and child.data == INDEX_RULE), None)

    def _place(self, key: str, tree: Tree, values: Sequence[Any], nodes: Sequence[Tree | None]) -> str | None:
        """Merge an indexed entry into the array its key names, or say where to store it.

        Return ``None`` once the entry is merged, or taken as leaving the key as it was,
        else the key to store it under as an ordinary entry; the module docstring says which
        entries join an array.
        """
        index = self._index_node(tree)
        positions = index_positions(index, len(values))
        if index is not None and positions is None:
            # A qualifier this does not model, a multidimensional one. Keeping it in the key
            # is what stops "v(1,1)" and "v(3,3)" from being read as the same key.
            return f"{key}({index.children[0]})"
        if index is None and key not in self._slots:
            if self._leaves_alone(key, values):
                # Nothing changes: the key keeps the reference it had, scalar or list, and
                # lists this entry only so that deleting the key deletes it too.
                self._record(key, replace(self._refs[key], entry_nodes=(tree,)))
                return None
            if not self._overwrites_partly(key, values):
                return key
        if key not in self._slots:
            self._slots[key] = self._seed_slots(key)
        place_indexed(self._slots[key], positions, values, nodes, keep_nulls=self._ctx.null_values == "keep")
        merged_values, merged_nodes = flatten_slots(self._slots[key])
        self._record(key, EntryRef(KEY_LIST, (tree,), tuple(merged_nodes), values=tuple(merged_values)))
        return None

    def _held(self, key: str) -> int:
        """Return how many values *key* already holds, none for a block or a null."""
        ref = self._refs.get(key)
        return 0 if ref is None else len(ref.value_nodes)

    def _overwrites_partly(self, key: str, values: Sequence[Any]) -> bool:
        """Report whether an unqualified entry of *values* leaves some of what *key* holds.

        It leaves the positions past its last value and, where a null keeps a value
        (``ConfigParser.null_values``), those of them it writes as nulls; a null past them
        leaves nothing. ``False`` for equal lengths keeps ``x = 1`` then ``x = 2`` the
        scalar ``2``.
        """
        held = self._held(key)
        nulls = self._ctx.null_values == "keep" and any(value is None for value in values[:held])
        return held > len(values) or nulls

    def _leaves_alone(self, key: str, values: Sequence[Any]) -> bool:
        """Report whether an unqualified entry of *values* leaves all of what *key* holds.

        So it does where a null keeps a value and the entry is nothing but nulls, no more of
        them than *key* holds values: ``x = 1`` then ``x =``.
        """
        nulls = self._ctx.null_values == "keep" and all(value is None for value in values)
        return nulls and len(values) <= self._held(key)

    def _seed_slots(self, key: str) -> dict[int, tuple[Any, Tree | None]]:
        """Lay out what a key holds as array positions, so an indexed entry can join it.

        Needed when the unqualified entry comes first: ``v = 1`` then ``v(2) = 2``.
        """
        ref = self._refs.get(key)
        if ref is None:
            return {}
        if ref.category == KEY_NULL:
            # A valueless assignment backs no value; as a position of an array that is a
            # hole, so it keeps no node either.
            return {1: (None, None)}
        values = list(entry_value(ref)) if ref.category == KEY_LIST else [entry_value(ref)]
        return {1 + offset: pair for offset, pair in enumerate(zip(values, ref.value_nodes, strict=True))}

    def _get_key(self, tree: Tree) -> str:
        """Return the key an entry writes: its normalised name, then its array qualifier.

        The result is the normalised name, as this format's key case says.
        """
        return self._ctx.normalise_key(key_token(tree).value)

    @staticmethod
    def _value_nodes(tree: Tree) -> tuple[Tree | None, ...]:
        """Return the node backing each element of an entry, in the order written.

        A repeat appears once per element it covers, and ``None`` stands for a position the
        list skipped, so a list may be all ``None`` (``v = , ,``). Raises ``ValueError`` if
        the entry has no values and skips no position either.
        """
        found: list[Tree | None] = []
        for child in tree.children:
            if isinstance(child, Tree) and child.data == ELIDED_RULE:
                # A skipped position backs no node at all, which is what makes it read
                # as a null and unwritable -- the shape an unwritten array position has.
                found.append(None)
            elif is_value_node(child):
                # A repeat node holds several values at once, so it appears once per value
                # it covers and the nodes are no longer one-to-one with the tree's children.
                found.extend([child] * len(node_values(child)))
        if not found:
            raise ValueError("No values found in Tree")
        return tuple(found)

    def key_value(self, tree: Tree) -> None:
        """Interpreter callback for ``"key_value"`` rule nodes.

        A value whose type collects is one record of a list the key holds, which the file
        writes one entry per record; see ``ValueTypeHandler.collects``.

        Raises:
            ValueError: If the node holds more than one value, which means the grammar
                aliased it to the wrong category, or the key is written both as records and
                otherwise.
        """
        nodes = self._value_nodes(tree)
        key = self._get_key(tree)
        node = nodes[0]
        handler = None if node is None else VALUE_TYPE_HANDLER_REGISTRY.get(str(node.data))
        if node is not None and handler is not None and handler.collects:
            self._collect(key, tree, node)
            return
        self._refuse_records(key)
        stored = self._place(key, tree, element_values(nodes), nodes)
        if stored is None:
            return
        distinct = {id(node) for node in nodes}
        if len(distinct) > 1:
            raise ValueError("More than one value found in Tree")
        # "x = 3*1" is written where a single value goes but means three, so it reads as a
        # list: the category follows the number of values, not the rule that wrote them.
        category = KEY_VALUE if len(nodes) == 1 else KEY_LIST
        self._record(stored, EntryRef(category, (tree,), nodes))

    def key_list(self, tree: Tree) -> None:
        """Interpreter callback for ``"key_list"`` rule nodes."""
        nodes = self._value_nodes(tree)
        key = self._get_key(tree)
        self._refuse_records(key)
        stored = self._place(key, tree, element_values(nodes), nodes)
        if stored is not None:
            self._record(stored, EntryRef(KEY_LIST, (tree,), nodes))

    def key_block(self, tree: Tree) -> None:
        """Interpreter callback for ``"key_block"`` rule nodes.

        A key written as a block more than once has its blocks merged or kept apart: see
        ``_block_ref``.

        Raises:
            ValueError: If the key was already given a value. Merging would build a block
                out of a value node and quietly drop the value.
        """
        key = self._get_key(tree)
        index = self._index_node(tree)
        if index is not None:
            # An indexed derived type, "a(1)%b". Its elements are not gathered into a list
            # of blocks, so the qualifier stays in the key -- otherwise "a(1)%b" and
            # "a(2)%b" would read as one key and the first would be lost.
            key = f"{key}({index.children[0]})"
        for child in tree.children:
            if isinstance(child, Tree) and str(child.data) in self._ctx.block_rules:
                previous = self._refs.get(key)
                if previous is not None and previous.category != KEY_BLOCK:
                    raise ValueError(f"'{key}' is assigned a value and used as a block")
                # A block no primary rule holds is a chain, one block spelled over several
                # entries, so its components are read together whichever entry is read.
                chain = str(child.data) != self._ctx.block_rules[0]
                self._record(key, self._block_ref(tree, child, previous), chain=chain)
                return

    def _block_ref(self, tree: Tree, body: Tree, previous: EntryRef | None) -> EntryRef:
        """Build the reference for a block, folding it into any earlier one for the key.

        Only a repeat of the primary block rule is kept as a record, where the format reads
        repeats that way; any other is merged (``ConfigParser.repeated_blocks``).
        """
        primary = str(body.data) == self._ctx.block_rules[0]
        if previous is None:
            # Only a block held by the format's primary block rule has a body a new entry
            # can be written into: that is the only Lark start symbol.
            return EntryRef(KEY_BLOCK, (tree,), block_nodes=(body,), addable=primary)
        if primary and self._ctx.repeated_blocks == "separate":
            # Another record of the same block. A reader that stops at the first block of a
            # name never sees a merge of several, so each occurrence is kept, and as each is
            # a real node in the tree it stays addable in its own right.
            return EntryRef(KEY_BLOCK, (tree,), block_nodes=(*previous.block_nodes, body), addable=True)
        # Merged, since dropping the earlier blocks would lose data silently: a derived type
        # spells one component per line, so ``a%b = 1`` and ``a%c = 2`` are two entries
        # under the single key ``A``. The merged node is not in the parse tree but holds the
        # *real* children of both, so that updating a value through it mutates the tree and
        # the file is written back with only that value changed. It is never given to
        # ``AddParent``, so its children keep the ``.parent`` pointing into the real tree.
        # Nothing can be spliced into it and have that reach the file.
        last = previous.block_nodes[-1]
        merged = Tree(last.data, [*last.children, *body.children])
        return EntryRef(KEY_BLOCK, (tree,), block_nodes=(*previous.block_nodes[:-1], merged), addable=False)

    def key_null(self, tree: Tree) -> None:
        """Interpreter callback for ``"key_null"`` rule nodes."""
        key = self._get_key(tree)
        self._refuse_records(key)
        if self._index_node(tree) is not None or key in self._slots or self._leaves_alone(key, (None,)):
            # A valueless assignment can carry a qualifier too, and then it sets one
            # position of an array the other entries fill in: "v(2) = 3" beside "v(1) ="
            # is [None, 3], not a bare None that discards the 3. Where a null keeps a value,
            # one after a value leaves it: "x = 1" then "x =" is 1.
            stored = self._place(key, tree, (None,), (None,))
            if stored is None:
                return
            key = stored
        self._record(key, EntryRef(KEY_NULL, (tree,)))
