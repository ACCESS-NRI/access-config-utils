# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Changing a Lark parse tree without losing the ability to write it back out.

Round-trip fidelity is the constraint every function here works under: the tree that comes
out has to be one the grammar could have produced, or the reconstructor refuses to write
it. That rules out building nodes by hand, which is why a new entry is *parsed* into
existence by ``parse_entry_nodes`` rather than assembled, and it is why deleting an entry
may need ``prune_empty_wrappers``, ``drop_stranded_blanks`` and
``merge_adjacent_repetitions`` to repair the shape it leaves behind. There are three
repairs because a grammar can be underivable in three ways once an entry goes:

- A wrapper that *required* the entry is left empty. A line rule is an assignment followed
  by an optional comment and newline, so without the assignment it derives nothing. The
  wrapper is dropped along with the entry, and with it the entry's trailing comment, which
  described the line that has gone. A repetition rule is never dropped: it accepts any
  number of children, none included, and holds the blank lines and free text that belong to
  the file rather than to any one entry.
- A blank before a separator the grammar leaves out of the tree can be left at an end of
  its container. The comma joining two namelist assignments on a line is written by the
  reconstructor between them, but the blank before it is a node of the line: with either
  assignment gone, the blank stands where nothing derives it. It is dropped by position,
  the blank before the entry first, then the one after it, and only while the container
  does not derive.
- Entries and the text around them may have to alternate. Where the text between two blocks
  is one node, removing a block leaves two such nodes side by side, which the start rule
  cannot derive. Merging them restores a shape the grammar accepts, and keeps the text
  exactly, since the merged node holds both sets of children in order.

A fourth, ``join_line_before``, keeps the text from running together in a tree that still
derives. A line may stop short of its line break where only a blank parts it from the next:
the Fortran ``a = 1 b = 2`` is two lines, the first ending at the ``1``, and the blank is
part of the entry after it. With that entry gone, the rest of its line would run on from
the line before, or be pruned with it, line break and all: ``a = .true. b = 2`` with a CICE
``,c = 3`` on the next line was written as ``a = .true.c = 3``. The line before takes the
rest of the line instead, its line break and any entries after the one deleted, which the
reconstructor joins to it with a separator. So does a line led by the last component of a
derived type, once its wrappers are pruned. An entry ending in a skipped position takes
nothing: its comma already parts it from what follows, and the join would write another.

A fifth, ``join_line_after``, mends the other end of the line. That comma is all that parts
such an entry from the next assignment, which starts a line of its own, and it goes with the
entry: ``a = .true.,b = 1,,c = .false.`` was written as ``a = .true.c = .false.``. The line
before takes what followed instead, and the reconstructor joins the two with a separator.
Where neither has a line rule around it, no separator can be written, and what followed
takes the blank that parted the deleted entry from the one before, where it has none of its
own. A blank or comment line after the entry needs nothing: its line break parts it from the
line before. Nodes are found by identity throughout, since a ``Tree`` equals any of the
same shape.

Reading a tree is ``tree_navigation``; this module only changes one.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import takewhile
from typing import TYPE_CHECKING, Any

from lark import Token, Tree
from lark.exceptions import UnexpectedInput

from access.config.grammar_contract import (
    COMMENT_RULES,
    ELIDED_RULE,
    ENTRY_CATEGORIES,
    KEY_RULE,
    REPEAT_RULE,
    WS_RULE,
)
from access.config.grammar_values import VALUE_TYPE_HANDLER_REGISTRY, identical_values
from access.config.tree_navigation import AddParent, contains_entry, key_token, repeat_parts, token_value

if TYPE_CHECKING:
    from lark import Lark
    from lark.reconstruct import Reconstructor

    from access.config.grammar_compiled import GrammarInfo


def update_node_value(rule_node: Tree, value: Any) -> None:
    """Update the value stored in a value-type rule node.

    A node that already holds *value* is left as it is, so writing a list leaves the
    elements that did not change written exactly as they were (``1.0d0`` stays ``1.0d0``),
    and a value that cannot be written anew, such as a NaN, can be written over itself.

    Raises:
        TypeError: If the node is not a value-type node, or *value* is of another type.
    """
    text = rewritten_text(rule_node, value)
    # The Token storing the value is always the first child of a value-type rule node.
    token = rule_node.children[0]
    assert isinstance(token, Token)
    if text != token:
        rule_node.children[0] = token.update(value=text)


def rewritten_text(rule_node: Tree, value: Any) -> str:
    """Return the token text that writes *value* over a value-type node.

    The node's own text if it already holds *value*; see ``ValueTypeHandler.rewrite``.

    Raises:
        TypeError: If the node is not a value-type node, or holds another type.
    """
    handler = VALUE_TYPE_HANDLER_REGISTRY.get(str(rule_node.data))
    if handler is None:
        raise TypeError("Trying to change value type")
    return handler.rewrite(value, str(rule_node.children[0]))


def parse_entry_nodes(lark: Lark, container: str, snippet: str) -> list[Tree | Token]:
    """Parse the text of a new entry into nodes ready to be spliced into a container.

    Parsing the synthesised text with the container rule as the start symbol is what makes
    this safe: the nodes are the ones Lark would have produced for a file containing the
    entry, so there is no need to replicate Lark's rule inlining, aliasing or terminal
    renaming. Text that does not fit the grammar raises here, rather than producing a tree
    that cannot be written back out.

    *container* must be among the parser's start symbols. The nodes' interiors have
    ``.parent`` set; ``splice_entry_nodes`` sets it on the nodes themselves.

    Raises:
        UnexpectedInput: If *snippet* is not valid in *container*.
    """
    parsed = lark.parse(snippet, start=container)
    children = parsed.children if str(parsed.data) == container else [parsed]

    # Drop nodes that matched no text. A rule able to derive the empty string produces one
    # of these -- a rule for the text between blocks may be one -- and splicing it would put
    # a second empty node beside the container's own, which the grammar cannot derive and
    # the reconstructor therefore refuses to write out. Only the top level is filtered: a
    # block being created is legitimately an empty node, and it is nested, not top-level.
    nodes = [child for child in children if not (isinstance(child, Tree) and not child.children)]

    for node in nodes:
        if isinstance(node, Tree):
            AddParent().visit(node)
    return nodes


def splice_entry_nodes(container: Tree, nodes: Sequence[Tree | Token], index: int) -> None:
    """Insert freshly parsed entry nodes into a container, at child position *index*.

    Kept separate from ``parse_entry_nodes`` so a candidate entry can be validated in full
    before the tree is touched: everything before this call is reversible, and this is not.
    """
    for node in nodes:
        if isinstance(node, Tree):
            node.parent = container  # type: ignore[attr-defined]
    container.children[index:index] = nodes


def replace_entry_contents(entry: Tree, fresh: Tree) -> None:
    """Make *entry* hold what *fresh* holds, keeping the node itself.

    An entry node is what the references to an entry name, and what a line holding other
    entries keeps in its place, so a rewritten entry keeps its node and takes on the
    children of a freshly parsed one instead. The children are moved, not copied.
    """
    for child in fresh.children:
        if isinstance(child, Tree):
            child.parent = entry  # type: ignore[attr-defined]
    entry.children = fresh.children
    entry.data = fresh.data


def rewrite_key(entry: Tree, text: str) -> None:
    """Write *text* in place of the key of *entry*, as a token of the type it had.

    An entry may spell its key more than once -- MOM6 writes a block's key again to close
    it -- and every one spelled as the first is rewritten. Nothing checks that the grammar
    reads *text* as a key there: that is for the caller, on a copy.

    Raises:
        ValueError: If no ``key`` rule node is among the children.
    """
    old = key_token(entry)
    for child in entry.children:
        if isinstance(child, Tree) and child.data == KEY_RULE and child.children[0] == old:
            child.children[0] = old.update(value=text)


def blank_comments(node: Tree) -> None:
    """Write every comment at or below *node* as nothing, so its text is not copied.

    Used on a copy of part of a file whose layout a new entry or element is to take on,
    without taking on someone else's comment. A carriage return the comment ran up to is
    kept: a comment rule may stop only at the line feed, and the line it ends has to keep
    its Windows line ending.
    """
    for subtree in node.iter_subtrees():
        if subtree.data in COMMENT_RULES:
            subtree.children = [
                child.update(value="\r" if child.endswith("\r") else "") if isinstance(child, Token) else child
                for child in subtree.children
            ]


def remove_entry_node(entry_node: Tree, info: GrammarInfo, reconstructor: Reconstructor) -> None:
    """Unlink an entry from the tree, repairing the shape its removal leaves behind.

    Five repairs, explained in the module docstring: ``join_line_before`` for the rest of a
    line that a blank alone parted from the one before, ``prune_empty_wrappers`` for a
    wrapper that *required* the entry, ``drop_stranded_blanks`` for a blank it shared a
    separator with, ``merge_adjacent_repetitions`` for the text either side, and
    ``join_line_after`` for what the comma ending a skipped position parted from the line.
    """
    # Where the entry stood in each node above it, to know the place it leaves in whichever
    # of them survives the pruning.
    places: list[tuple[Tree, int]] = []
    node = entry_node
    while hasattr(node, "parent"):
        places.append((node.parent, _position(node.parent.children, node)))
        node = node.parent
    parted = _parted_by_skipped(entry_node, info)
    container: Tree = entry_node.parent  # type: ignore[attr-defined]
    _unlink(entry_node, container, info)
    container = prune_empty_wrappers(container, info)
    drop_stranded_blanks(container, next(at for parent, at in places if parent is container), reconstructor)
    merge_adjacent_repetitions(container, info)
    if parted is not None:
        join_line_after(*parted, info)


def _unlink(node: Tree, parent: Tree, info: GrammarInfo) -> None:
    """Remove *node* from *parent*, and join the line before to what is left if it led."""
    at = _position(parent.children, node)
    del parent.children[at]
    if at == 0:
        join_line_before(parent, info)


def _position(children: list[Tree | Token], node: Tree) -> int:
    """Return where *node* itself is in *children*: a ``Tree`` equals its lookalikes."""
    return next(at for at, child in enumerate(children) if child is node)


def join_line_before(line: Tree, info: GrammarInfo) -> None:
    """Give the line before what is left of a line whose first entry has just been deleted.

    Only where the line before runs on into this one, ending with an entry rather than with
    its line break. Then it is either an entry with no line rule around it, which *line*
    takes in place of the one deleted, or a line of the same rule, which takes the children
    of *line* and leaves it empty for ``prune_empty_wrappers`` to drop. An entry ending in a
    skipped position is left as it is: its comma already parts it from what follows, and
    the line would write another, a null more.
    """
    if info.is_repetition_rule(str(line.data)) or not hasattr(line, "parent"):
        return
    lines = line.parent.children  # type: ignore[attr-defined]
    at = _position(lines, line)
    before = lines[at - 1] if at else None
    if not isinstance(before, Tree) or _ends_elided(before):
        return
    if before.data in ENTRY_CATEGORIES:
        del lines[at - 1]
        line.children.insert(0, before)
        before.parent = line  # type: ignore[attr-defined]
    elif before.data == line.data and contains_entry(before.children[-1]):
        for child in line.children:
            if isinstance(child, Tree):
                child.parent = before  # type: ignore[attr-defined]
        before.children.extend(line.children)
        line.children.clear()


def _parted_by_skipped(entry_node: Tree, info: GrammarInfo) -> tuple[Tree, Tree] | None:
    """Return the line *entry_node* ends with a skipped position, and what follows the line.

    The line is the entry itself where no line rule is around it. ``None`` where the entry
    ends otherwise, where more of its line follows it, or where no entry follows the line.
    """
    if not _ends_elided(entry_node):
        return None
    node = entry_node
    while not info.is_repetition_rule(str(node.parent.data)):  # type: ignore[attr-defined]
        if node is not node.parent.children[-1]:  # type: ignore[attr-defined]
            return None
        node = node.parent  # type: ignore[attr-defined]
    lines = node.parent.children  # type: ignore[attr-defined]
    at = _position(lines, node) + 1
    return (node, lines[at]) if at < len(lines) and contains_entry(lines[at]) else None


def join_line_after(line: Tree, after: Tree, info: GrammarInfo) -> None:
    """Join to the line before what a deleted entry's skipped position parted from it.

    *line* is the line the entry ended, or the entry where no line rule was around it, and
    *after* what followed that line. The comma ending the skipped position was all that
    parted the two, so the line before takes *after*, and the reconstructor writes a
    separator between them, as in ``join_line_before``: the children of a line of its own
    rule, or an entry with no line rule around it. Where neither has one, no separator can
    be written, and *after*, unless it starts with a blank of its own, takes the blank that
    parted *line* from the entry before.
    """
    lines = after.parent.children  # type: ignore[attr-defined]
    if after.data not in ENTRY_CATEGORIES:
        join_line_before(after, info)
        if not after.children:
            del lines[_position(lines, after)]
        return
    at = _position(lines, after)
    before = lines[at - 1] if at else None
    if not isinstance(before, Tree) or _ends_elided(before):
        return
    if before.data in ENTRY_CATEGORIES:
        blanks = [] if _is_blank(after.children[0]) else list(takewhile(_is_blank, line.children))
        for blank in blanks:
            blank.parent = after  # type: ignore[union-attr]
        after.children[:0] = blanks
    elif contains_entry(before.children[-1]):
        del lines[at]
        before.children.append(after)
        after.parent = before  # type: ignore[attr-defined]


def _ends_elided(node: Tree) -> bool:
    """Report whether *node* ends with a skipped position, as ``a = 1, ,`` does."""
    while isinstance(node, Tree) and node.data != ELIDED_RULE and node.children:
        node = node.children[-1]
    return isinstance(node, Tree) and node.data == ELIDED_RULE


def prune_empty_wrappers(node: Tree, info: GrammarInfo) -> Tree:
    """Remove the nodes that existed only to wrap an entry that has just been deleted.

    Climb from *node*, the one the entry was removed from, dropping each node that holds no
    entry, and return the nearest survivor: the container where a repair pass should run.
    A node dropped from the front of its parent hands the rest of that parent to the line
    before, as the entry does (``join_line_before``): the last component of a derived type
    leads its line from inside its wrappers.
    """
    # The climb stops at a repetition rule, which may be empty, and at a node with no
    # ``.parent``, the root of the whole tree. The root of a nested configuration has one,
    # since it sits in a larger tree that has to stay derivable: pruning goes on past it.
    while hasattr(node, "parent") and not info.is_repetition_rule(str(node.data)) and not _holds_entry(node):
        parent: Tree = node.parent  # type: ignore[attr-defined]
        _unlink(node, parent, info)
        node = parent
    return node


def _holds_entry(node: Tree) -> bool:
    """Report whether any of *node*'s children still holds an entry.

    Asked of the children, not the node: a wrapper that is itself an entry can still be
    emptied, as a derived type's ``key_block`` is, and ``a%`` on its own cannot be derived.
    """
    return any(contains_entry(child) for child in node.children)


def drop_stranded_blanks(container: Tree, gap: int, reconstructor: Reconstructor) -> None:
    """Drop the blanks beside a removed entry that leave its container underivable.

    *gap* is the position the entry, or the wrapper pruned with it, held among the children
    of *container*. The blank just before it goes first, then the one just after it, until
    the container derives or no blank is beside the gap. A container that derives is left
    alone, so a blank the grammar accepts where it is stays.
    """
    children = container.children
    while True:
        if gap > 0 and _is_blank(children[gap - 1]):
            gap -= 1
        elif not (gap < len(children) and _is_blank(children[gap])):
            return
        try:
            reconstructor.match_tree(container, str(container.data))
        except UnexpectedInput:
            del children[gap]
        else:
            return


def _is_blank(node: Tree | Token) -> bool:
    """Report whether *node* is a ``ws`` node."""
    return isinstance(node, Tree) and node.data == WS_RULE


def merge_adjacent_repetitions(container: Tree, info: GrammarInfo) -> None:
    """Rejoin sibling nodes that became adjacent because an entry between them was removed.

    Adjacent siblings of one plain repetition rule become a single node holding both sets of
    children in order, so the text is kept exactly. Everything else is left alone.
    """
    index = 1
    while index < len(container.children):
        previous, current = container.children[index - 1], container.children[index]
        # Only a plain repetition rule accepts the children of two nodes combined.
        if (
            isinstance(previous, Tree)
            and isinstance(current, Tree)
            and previous.data == current.data
            and info.is_repetition_rule(str(current.data))
        ):
            for child in current.children:
                if isinstance(child, Tree):
                    child.parent = previous  # type: ignore[attr-defined]
            previous.children.extend(current.children)
            del container.children[index]
        else:
            index += 1


# --- Writing a list through the nodes backing it ---


def write_values(refs: Sequence[Tree | None], values: Sequence[Any]) -> None:
    """Write a whole list of values through the nodes backing it.

    One value per node, written in place. Two things complicate that, and both come from a
    list whose elements are not written one for one in the file:

    - A repeat backs several elements at once, so ``6*9.0`` is six of them, and it appears
      in *refs* once for each. Giving them all the same new value rewrites the repeated
      token, ``6*9.0`` to ``6*9.5``; any other change to one of them would split the run,
      which cannot be done in place.
    - An array can have positions no entry wrote, which have no node to write through: they
      are ``None`` in *refs*.

    The write is all or nothing: every value is checked, and every token text worked out,
    before the first node changes.

    Raises:
        ValueError: If a value was assigned to a position the file never wrote, or to part
            of a repeat.
        TypeError: If a value is not of the type of the element it replaces, or the format
            cannot write it.
    """
    runs: dict[int, tuple[Tree, list[Any]]] = {}
    for ref, value in zip(refs, values, strict=True):
        if ref is None:
            if value is not None:
                raise ValueError(
                    "Cannot write to an array position the file leaves unset; assign a whole new list instead"
                )
        else:
            # Keyed on identity: a Tree hashes by its contents, so two nodes written the
            # same way would collide.
            runs.setdefault(id(ref), (ref, []))[1].append(value)

    writes = [write for node, run in runs.values() if (write := _run_text(node, run)) is not None]
    for target, text in writes:
        token = target.children[0]
        assert isinstance(token, Token)
        if text != token:
            target.children[0] = token.update(value=text)


def _run_text(node: Tree, values: Sequence[Any]) -> tuple[Tree, str] | None:
    """Return the node to write and its new token text, or ``None`` if nothing changes.

    *values* are those of the elements *node* backs: one, or all of a repeat's, in which
    case the node returned is the one it repeats. Raises what ``write_values`` documents.
    """
    if node.data != REPEAT_RULE:
        return node, rewritten_text(node, values[0])
    _, inner = repeat_parts(node)
    if inner is None:
        # A run of nulls has no type to write a value in.
        if any(value is not None for value in values):
            raise TypeError("Trying to change value type")
        return None
    if all(identical_values(token_value(inner), value) for value in values):
        return None
    if not all(identical_values(values[0], value) for value in values):
        raise ValueError(
            f"Cannot change part of the repeat {node.children[0]}: it stands for {len(values)} elements, "
            "and only all of them together can be given another value; delete it and assign it again"
        )
    return inner, rewritten_text(inner, values[0])
