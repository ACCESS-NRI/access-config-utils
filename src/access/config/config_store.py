# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""The parse tree behind one configuration, and the operations that keep it in step.

A parsed configuration is two things at once: a dict a caller reads and writes, and a parse
tree that has to keep saying the same thing so the file can be written back out unchanged.
``ConfigStore`` is the second of those. It owns one container rule node, the reference to
every entry below it, the parse context, and the whitespace a block created this session
should inherit -- and it exposes the things that can happen to an entry: read it, replace
its value, add it, rename it, remove it.

Splitting it out is what leaves ``Config`` as a dict and nothing else. The store knows
nothing about ``dict``; ``Config`` knows nothing about ``Tree``.

A block gets a store of its own, made by ``child``, which is also where the created-block
whitespace is handed down. That is the only reason a store knows about its neighbours.
``merged_child`` makes one store of the blocks of several keys, for a format that reads them
as one, as Rose reads a section whose header is written both with and without ignore marks.

Every *key* a method takes is a normalised one, the form ``refs`` is keyed by. ``add_path``
is the exception: it takes the path as the caller wrote it, which is what the text of the
new entry spells, and normalises it itself.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from lark import Tree
from lark.exceptions import UnexpectedInput

from access.config.config_insert import entry_category, insert_entry
from access.config.config_resize import fill_entry, resize_entry, retype_entry
from access.config.entry_style import (
    EntryStyle,
    donor_template,
    indent_of,
    probe_entry_style,
    probe_sibling_block_style,
)
from access.config.grammar_contract import KEY_BLOCK, KEY_LIST, KEY_NULL, KEY_VALUE
from access.config.grammar_values import VALUE_TYPE_HANDLER_REGISTRY, UnsupportedEntryError, identical_values
from access.config.list_layout import align_values
from access.config.tree_edits import parse_entry_nodes, remove_entry_node, rewrite_key, update_node_value, write_values
from access.config.tree_navigation import (
    entry_chain,
    entry_insertion_index,
    entry_nodes,
    first_block_line,
    key_token,
    line_index,
    locate_entry,
    node_at,
)
from access.config.tree_reader import EntryRef, entry_value, read_entries

if TYPE_CHECKING:
    from access.config.grammar_compiled import ParseContext

# A number or a logical is written by a rule whose terminal settles both where its text ends
# and what it means, so writing one in place cannot make it read as something else, and
# nothing at all writes no text. Only text and records are read back: that is what a bare
# rule can write as another value, and it keeps a list of numbers free of a parse per write.
_SETTLED_TYPES = (bool, int, float, complex, type(None))


def _types(value: Any) -> set[type]:
    """Return the types of a scalar, or of the elements of a list."""
    return {type(item) for item in value} if isinstance(value, list) else {type(value)}


def _reads_alike(first: Mapping[str, EntryRef], second: Mapping[str, EntryRef], ctx: ParseContext) -> bool:
    """Report whether two readings hold the same keys, in order, with identical values."""
    return list(first) == list(second) and all(_same_entry(first[key], second[key], ctx) for key in first)


def _same_entry(first: EntryRef, second: EntryRef, ctx: ParseContext) -> bool:
    """Report whether two entries of a key hold the same, a block's contents included.

    Values of two other categories are never identical: ``None``, a scalar and a list.
    """
    if KEY_BLOCK not in (first.category, second.category):
        return identical_values(entry_value(first), entry_value(second))
    return (
        first.category == second.category
        and len(first.block_nodes) == len(second.block_nodes)
        and all(
            _reads_alike(read_entries(mine, ctx), read_entries(theirs, ctx), ctx)
            for mine, theirs in zip(first.block_nodes, second.block_nodes, strict=True)
        )
    )


class ConfigStore:
    """The parse tree of one container, and the entries currently in it.

    Args:
        tree (Tree): The container rule node: the root of a parsed file, or a ``block``.
        ctx (ParseContext): The compiled grammar and the per-parser settings.
        addable (bool): Whether a new entry can be spliced into *tree*. False for a block
            merged from several in the file, whose root is not itself in the parse tree, so
            splicing into it would change nothing that gets written out.
    """

    tree: Tree  # The container rule node this store owns.
    ctx: ParseContext  # Compiled grammar and per-parser settings.
    refs: dict[str, EntryRef]  # Where each key's entry lives, keyed by normalised key.
    # The style for a new entry when this container holds no entry to copy. Set on a block
    # created by an assignment, which is empty and so has no style of its own yet.
    fallback_style: EntryStyle
    addable: bool  # Whether a new entry can be spliced into this container

    def __init__(self, tree: Tree, ctx: ParseContext, addable: bool = True) -> None:
        self.tree = tree
        self.ctx = ctx
        self.addable = addable
        self.fallback_style = EntryStyle()
        self.refs = read_entries(tree, ctx)

    def child(self, ref: EntryRef, index: int = 0) -> ConfigStore:
        """Return the store for the contents of a block held by this container.

        *ref* is a ``key_block`` reference read from this container. *index* picks the
        occurrence to open of a block the file writes more than once and this format reads
        as separate records; it is zero for every other block, which has exactly one.
        """
        return ConfigStore(ref.block_nodes[index], self.ctx, addable=ref.addable)

    def merged_child(self, keys: Sequence[str]) -> ConfigStore:
        """Return a store reading the blocks of several keys held by this container as one.

        *keys* are keys of ``key_block`` entries. Their blocks are read in the order the
        file writes them, as the reader merges the blocks of one key, so a key written in
        more than one of them reads as it is written last. The node read is not in the parse
        tree, so nothing can be added to the store.
        """
        written = {id(entry) for key in keys for entry in self.refs[key].entry_nodes}
        bodies = [
            child
            for entry in self.tree.iter_subtrees_topdown()
            if id(entry) in written
            for child in entry.children
            if isinstance(child, Tree) and str(child.data) in self.ctx.block_rules
        ]
        merged = Tree(bodies[-1].data, [child for body in bodies for child in body.children])
        return ConfigStore(merged, self.ctx, addable=False)

    def block_writing_last(self, keys: Sequence[str], entry_key: str) -> str:
        """Return which of the ``key_block`` keys *keys* writes *entry_key* last.

        *entry_key* is a key of the store ``merged_child`` returns for *keys*, so the entry
        that store reads for it is in the blocks of the key returned.
        """
        last = self.merged_child(keys).refs[entry_key].entry_nodes[-1]
        return next(
            key
            for key in keys
            for entry in self.refs[key].entry_nodes
            if any(node is last for node in entry.iter_subtrees_topdown())
        )

    def replace(self, key: str, value: Any, origins: Sequence[int | None] | None = None) -> None:
        """Write a new value into an entry that already exists.

        A scalar, or a list of the length it has, is written in place, node by node. A
        scalar written into an entry that has no value makes it one that has. A list
        of a different length is laid out afresh, with each new value matched to the old one
        it stands in for, so that what stays keeps its place. A list of records, which the
        file writes one entry per record, changes length by gaining and losing entries; see
        ``_resize_records``.

        For a list of a different length, *origins* gives the position of the old element
        each new value stands in for, or ``None`` for a new one; where the caller does not
        know, it is worked out by aligning the two lists.

        A value of another type, which the entry would refuse, is written where the old one
        was instead, a list for a scalar or the reverse included, if the parser's
        ``type_changes`` takes it (``_takes``).

        Raises:
            TypeError: If the new value's type does not match what the entry holds, a value
                standing in for an old element is of another type, or a new element is not
                of the type the old ones all have, and ``type_changes`` does not take it.
            ValueError: If fewer than two values are asked for (none, for a list of
                records), or the entry's values are not written one per node in a single
                entry.
            UnsupportedEntryError: If the format cannot write the list asked for, or the
                value asked for into an entry that has none or where the old one was, or a
                value written in place would read back as something else.
        """
        ref = self.refs[key]
        if ref.category == KEY_NULL and not isinstance(value, list):
            self.refs[key] = fill_entry(ref, self.ctx, key, value, self._style_at(ref))
            return
        try:
            self._write(ref, key, value, origins)
        except UnsupportedEntryError:
            raise
        except TypeError:
            if not self._takes(ref, value):
                raise
            self.refs[key] = retype_entry(ref, self.ctx, key, value, self._style_at(ref))

    def _write(self, ref: EntryRef, key: str, value: Any, origins: Sequence[int | None] | None) -> None:
        """Write *value*, of the kind and type *ref*'s entry holds; see ``replace``."""
        if ref.category != (KEY_LIST if isinstance(value, list) else KEY_VALUE):
            raise TypeError(f"Trying to change the type of variable '{key}'")
        if not isinstance(value, list):
            node = ref.value_nodes[0]
            # A None node means an array position the file never wrote, which only a
            # key_list entry can have; a key_value always has the one node it names.
            assert node is not None
            self._check_in_place(key, value, [node], [value])
            update_node_value(node, value)
        elif len(ref.value_nodes) == len(value):
            self._check_in_place(key, value, ref.value_nodes, value)
            write_values(ref.value_nodes, value)
        else:
            origins = align_values(entry_value(ref), value) if origins is None else origins
            if ref.collected:
                self._resize_records(key, value, origins)
            else:
                self.refs[key] = resize_entry(ref, self.ctx, key, value, origins)

    def _check_in_place(self, key: str, value: Any, nodes: Sequence[Tree | None], values: Sequence[Any]) -> None:
        """Refuse to write *values* through *nodes* where they would read back otherwise.

        Text a value's rule writes can mean something else where it stands:
        ``Path("1e+05")`` written bare reads back as a float, and ``Path("x#y")`` as a path
        and a comment. So the write is made first in a copy of each line it changes, which
        is written out and parsed back, and has to read as the copy does, as a new entry
        has to. Nothing changes until every line has; what ``write_values`` raises is raised
        here first. Values that are all numbers, logicals or ``None`` are not read back
        (``_SETTLED_TYPES``); otherwise each line is parsed once, the whole of a list
        written on it.

        Raises:
            UnsupportedEntryError: If a line changed does not read back as written.
        """
        if all(type(item) in _SETTLED_TYPES for item in values):
            return
        lines: dict[int, tuple[Tree, Tree, Tree]] = {}
        probes: list[Tree | None] = []
        for node in nodes:
            if node is None:
                probes.append(None)
                continue
            container, line, path = locate_entry(node, self.ctx.lark.options.start)
            if id(line) not in lines:
                lines[id(line)] = (container, line, copy.deepcopy(line))
            probes.append(node_at(lines[id(line)][2], path))
        write_values(probes, values)
        for container, line, probe in lines.values():
            if probe != line and not self._reads_back(Tree(container.data, [probe])):
                raise UnsupportedEntryError(f"Cannot write {value!r} to '{key}': it would read back as something else")

    def _reads_back(self, container: Tree) -> bool:
        """Report whether *container*, written out and parsed back, reads as it does."""
        text = self.ctx.reconstructor.reconstruct(container)
        try:
            nodes = parse_entry_nodes(self.ctx.lark, str(container.data), text)
            read = read_entries(Tree(container.data, list(nodes)), self.ctx)
        except (UnexpectedInput, ValueError, TypeError):
            return False
        return _reads_alike(read, read_entries(container, self.ctx), self.ctx)

    def _takes(self, ref: EntryRef, value: Any) -> bool:
        """Report whether the parser's ``type_changes`` lets *ref*'s entry take *value*.

        Only a scalar or a list that is not records can: ``"shape"`` where every value
        is of the one type the old ones all are, ``"any"`` whatever the types.
        """
        if ref.category not in (KEY_VALUE, KEY_LIST) or ref.collected:
            return False
        if self.ctx.type_changes == "shape":
            # A position the file skips has no type, so the old values' types leave it out.
            return len(_types(value)) == 1 and _types(value) == _types(entry_value(ref)) - {type(None)}
        return self.ctx.type_changes == "any"

    def _style_at(self, ref: EntryRef) -> EntryStyle:
        """Return how a new entry in place of *ref*'s is written: as those above it."""
        upto = line_index(self.tree, ref.entry_nodes[0])
        return probe_entry_style(self.tree, self.ctx.reconstructor, upto=upto)

    def _resize_records(self, key: str, values: Sequence[Any], origins: Sequence[int | None]) -> None:
        """Change how many records a key holds, an entry per record, all or nothing.

        Each new record is written beside the one before it, or before the old first if it
        comes first, as a copy of that neighbour; *origins* is as in ``replace``.
        """
        # Check everything first, and have a new record that cannot be written take the ones
        # written before it back out: a refused list must leave the file as it was.
        nodes = self._check_records(key, values, origins)
        kept = [(nodes[origin], value) for value, origin in zip(values, origins, strict=True) if origin is not None]
        self._check_in_place(key, values, [node for node, _ in kept], [value for _, value in kept])
        entries = self.refs[key].entry_nodes
        written = self._insert_records(key, values, origins)
        for node, value in kept:
            update_node_value(node, value)
        for entry in entries:
            if not any(entry is kept for kept in written):
                remove_entry_node(entry, self.ctx.info, self.ctx.reconstructor)
        self.reread()

    def _check_records(self, key: str, values: Sequence[Any], origins: Sequence[int | None]) -> list[Tree]:
        """Return the value node of each old record, refusing a list that cannot be written.

        It runs before anything is changed. An empty list is refused because it would delete
        the key, and a deletion is not an edit.
        """
        if not values:
            raise ValueError(f"A list of records keeps at least one: delete '{key}' to remove them all")
        nodes = [node for node in self.refs[key].value_nodes if node is not None]
        handler = VALUE_TYPE_HANDLER_REGISTRY[str(nodes[0].data)]
        if not all(handler.type_check(value) for value in values):
            raise TypeError(f"Trying to change the type of a record of '{key}'")
        if any(origin is None for origin in origins) and not self.addable:
            raise UnsupportedEntryError(f"Cannot add a record to '{key}': this block has no body in the file for it")
        return nodes

    def _insert_records(self, key: str, values: Sequence[Any], origins: Sequence[int | None]) -> list[Tree]:
        """Write each new record, and return the entry holding every record, in order.

        A new record that cannot be written takes the ones written before it back out, and
        the error ``insert_entry`` raised propagates.
        """
        entries = self.refs[key].entry_nodes
        written: list[Tree] = []
        try:
            for value, origin in zip(values, origins, strict=True):
                if origin is not None:
                    written.append(entries[origin])
                else:
                    neighbour = written[-1] if written else entries[0]
                    written.append(self._insert_record(value, neighbour, after=bool(written)))
        except (ValueError, TypeError):
            for entry in written:
                if not any(entry is old for old in entries):
                    remove_entry_node(entry, self.ctx.info, self.ctx.reconstructor)
            raise
        return written

    def _insert_record(self, value: Any, neighbour: Tree, *, after: bool) -> Tree:
        """Write a record beside another of the same key, as a copy of it.

        The copy takes the neighbour's spacing, spelling of the key and notation of each
        parameter the two share. It goes after *neighbour* if *after*, and before it if not.
        """
        line = line_index(self.tree, neighbour)
        index = entry_insertion_index(self.tree, line) if after else line
        template = donor_template(self.tree.children[line], neighbour, self.ctx.reconstructor)
        style = EntryStyle(indent_of(neighbour), (((1, KEY_VALUE), template),)) if template else EntryStyle()
        ref = insert_entry(self.tree, self.ctx, [str(key_token(neighbour))], value, style, index, KEY_VALUE)
        return ref.entry_nodes[0]

    def add_path(self, raw_keys: Sequence[str], value: Any, category: str | None = None) -> EntryRef:
        """Write an entry for a key path this container does not have yet.

        One key is a plain entry, written after the last entry of the container. Where
        blocks run on to whatever follows them, an entry that is not a block goes after the
        last entry above the first block instead, and a block after every line that may not
        follow one. More are a
        chain, as in the Fortran ``a%b = 1``: a block written one component per line, each
        line repeating its key. Such a line goes after the last one sharing the most leading
        keys with it, so that a type's components stay together, and spells those keys the
        way that line does.

        The layout comes from the entries above the new one, or -- when there are none, as
        in a block created this session -- from the style handed down when it was created.

        *value* is stored under the innermost key; a ``dict`` creates an empty block, or a
        record if *category* is ``key_value``. The reference returned is to the new entry,
        read on its own: for a chain, to its outermost key, whose block holds the rest.

        Raises:
            ValueError: If a key is unusable, or *value* is a list too short to write.
            UnsupportedEntryError: If the format cannot express *value* here, or this
                container has no body in the file for a new entry to go in.
        """
        if not self.addable:
            raise UnsupportedEntryError(
                f"Cannot add '{raw_keys[-1]}': this block has no body in the file for a new entry to go in. "
                "It is either merged from several blocks, or written one component per line"
            )
        keys = [self.ctx.normalise_key(key) for key in raw_keys]
        index, spelled = self._insertion_point(keys, category or entry_category(value))
        style = probe_entry_style(self.tree, self.ctx.reconstructor, upto=index)
        if style.indent is None:
            style = self.fallback_style
        ref = insert_entry(self.tree, self.ctx, [*spelled, *raw_keys[len(spelled) :]], value, style, index, category)
        if len(keys) == 1:
            self.refs[keys[0]] = ref
        else:
            # The new line may extend a block the file already writes, which reads afresh.
            self.reread()
        return ref

    def _insertion_point(self, keys: Sequence[str], category: str) -> tuple[int, list[str]]:
        """Return where an entry for *keys* goes, and how the keys it shares are spelled.

        That is an index among the children of the container, and the leading keys shared
        with the line the entry follows, as that line spells them. *category* is the kind of
        entry: where a block runs on to whatever follows it, as a Rose section does, the
        container's order is kept. An entry that is not a block goes above the first block,
        or it would be read as part of that block, and a block goes where its rule lets it.
        """
        if len(keys) == 1:
            if not self.ctx.info.blocks_run_on:
                return entry_insertion_index(self.tree), []
            if category == KEY_BLOCK:
                return self._block_index(), []
            return entry_insertion_index(self.tree, upto=first_block_line(self.tree)), []
        after, spelled = None, []
        for position, line in enumerate(self.tree.children):
            for entry in entry_nodes(line) if isinstance(line, Tree) else []:
                shared = []
                for link, key in zip(entry_chain(entry), keys, strict=False):
                    token = key_token(link)
                    if self.ctx.normalise_key(token) != key:
                        break
                    shared.append(str(token))
                if shared and len(shared) >= len(spelled):
                    after, spelled = position, shared
        return entry_insertion_index(self.tree, after), spelled

    def _block_index(self) -> int:
        """Return where a new block goes in a container whose blocks run on.

        The first position from the last entry on that the container's rule accepts a block
        at, so a block goes past the lines that may not follow one, such as the comments and
        blank lines at the top of a Rose file with no section yet. Only the kinds of the
        children are matched, so this does not write anything out.
        """
        rule = str(self.tree.data)
        children = self.tree.children
        probe = Tree(KEY_BLOCK, [])
        index = entry_insertion_index(self.tree)
        return next(
            (
                position
                for position in range(index, len(children) + 1)
                if self._accepts(rule, [*children[:position], probe, *children[position:]])
            ),
            index,
        )

    def _accepts(self, rule: str, children: list) -> bool:
        """Report whether the rule of the container takes children of these kinds."""
        try:
            self.ctx.reconstructor.match_tree(Tree(rule, children), rule)
        except UnexpectedInput:
            return False
        return True

    def created_block_style(self, entry: Tree | None = None) -> EntryStyle:
        """Return the style the contents of a block just created should follow.

        A new block is empty, so nothing in it can say how its contents should be laid out.
        The nearest sibling block above it answers instead, falling back to this container's
        own style so that a block nested in a new block inherits it too rather than dropping
        back to the template's own indentation.

        *entry* is the entry just written, whose block is new; ``None`` searches every block
        of the container, from the last.
        """
        upto = None if entry is None else line_index(self.tree, entry)
        sibling = probe_sibling_block_style(self.tree, self.ctx.reconstructor, upto)
        return sibling if sibling.indent is not None else self.fallback_style

    def remove(self, key: str) -> None:
        """Unlink every entry that wrote a key, and forget its reference.

        There is more than one when the file assigned the key twice. Only the last
        assignment reached the configuration, so removing only that one would leave the
        earlier entries in the file and the key would come back the next time it was read.
        """
        for entry_node in self.refs[key].entry_nodes:
            remove_entry_node(entry_node, self.ctx.info, self.ctx.reconstructor)
        del self.refs[key]

    def rename(self, key: str, raw_key: str) -> None:
        """Write *raw_key* in place of the key of an entry, which stays as it is otherwise.

        The entry keeps its nodes, so what refers to them stays good. Its line is first
        written out with the new key and parsed back, and has to read as it did, with the
        new key for the old: the grammar is what says whether a name can be a key there. A
        key the file assigns more than once is renamed in each place, or in none.

        Raises:
            ValueError: If the entry is not written under a key of its own -- it is
                gathered from indexed entries or records, or is a block written one
                component per line -- or *raw_key* is not a name the format reads as a
                key there.
        """
        ref = self.refs[key]
        new = self.ctx.normalise_key(raw_key)
        for entry in ref.entry_nodes:
            container, line, path = locate_entry(entry, self.ctx.lark.options.start)
            before = list(read_entries(Tree(container.data, [line]), self.ctx))
            if ref.values is not None or ref.collected or len(entry_chain(entry)) != 1 or key not in before:
                raise ValueError(
                    f"Cannot rename '{key}': it is not written under a key of its own; delete it and assign it again"
                )
            probe = copy.deepcopy(line)
            rewrite_key(node_at(probe, path), raw_key)
            try:
                text = self.ctx.reconstructor.reconstruct(Tree(container.data, [probe]))
                nodes = parse_entry_nodes(self.ctx.lark, str(container.data), text)
                after = read_entries(Tree(container.data, list(nodes)), self.ctx)
            except (UnexpectedInput, ValueError, TypeError):
                after = {}
            if list(after) != [new if name == key else name for name in before] or after[new].category != ref.category:
                raise ValueError(f"Not a valid configuration key here: {raw_key!r}")
        for entry in ref.entry_nodes:
            rewrite_key(entry, raw_key)
        self.refs = {new if name == key else name: held for name, held in self.refs.items()}

    def file_order(self) -> list[tuple[str, int | None]]:
        """Return a ``(key, index)`` per entry, in the order the file writes the entries.

        A key read as separate items, an entry each -- records, or the occurrences of a
        block the format keeps apart -- has a pair per item, with its index. Any other key
        has one, with ``None``, at the last entry that writes it. ``refs`` has the keys in
        the order they are first written, which is another order where the file writes a
        key's entries apart.
        """
        position = {id(node): at for at, node in enumerate(self.tree.iter_subtrees_topdown())}
        order: dict[int, tuple[str, int | None]] = {}
        for key, ref in self.refs.items():
            if ref.collected or len(ref.block_nodes) > 1:
                for index, node in enumerate(ref.entry_nodes):
                    order[position[id(node)]] = (key, index)
            else:
                order[position[id(ref.entry_nodes[-1])]] = (key, None)
        return [order[at] for at in sorted(order)]

    def reread(self, ref: EntryRef | None = None) -> dict[str, EntryRef]:
        """Read the entries of the container again, after the tree has changed below it.

        Deleting an entry can take more than the entry with it: the wrappers a grammar
        cannot derive empty go too, up to a container that may be empty. A container above
        the one the deletion was made in may therefore have lost an entry, or hold
        references to nodes that are no longer in the tree.

        The store of a nested configuration is given *ref*, the ``key_block`` reference for
        its block as just read from the container above. The fresh references replace
        ``refs`` and are returned.
        """
        if ref is not None:
            # A block merged from several in the file is a node the reader builds, not one
            # in the parse tree, so reading the container above builds a new one: follow it,
            # or this store goes on reading the old one.
            assert ref.block_node is not None
            self.tree, self.addable = ref.block_node, ref.addable
        self.refs = read_entries(self.tree, self.ctx)
        return self.refs

    def render(self) -> str:
        """Write the tree back out as text, less the trailing newline ``parse`` added.

        A container with no entries left is still written out, because the tree may hold
        comments and blank lines that are genuinely part of the file. Only a grammar that
        cannot derive a container without entries falls back to the empty string, since for
        such a format there is no text left to write.
        """
        if self.refs:
            return self._reconstruct()
        try:
            return self._reconstruct()
        except UnexpectedInput:
            return ""

    def _reconstruct(self) -> str:
        """Write the tree out, less the trailing newline ``parse`` added."""
        # The reconstructor modifies the tree in place, so work on a deep copy.
        text = self.ctx.reconstructor.reconstruct(self.tree.__deepcopy__(None))
        return text[:-1] if text.endswith("\n") else text
