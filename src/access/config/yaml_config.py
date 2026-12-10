# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Utilities to handle YAML-based configuration files.

The ruamel.yaml parser provides round-trip parsing of YAML files and has all capabilities
we require. Here we simply provide wrappers around the ruamel.yaml classes so that the API
is the same/similar to the other parsers.

Round-trip loading keeps the comments, the key order and, with ``preserve_quotes``, the
quoting of every scalar. What it does not keep is the layout: ruamel.yaml writes everything
back with one set of indents, whatever the file used, and with its own spelling of some
values (``True`` as ``true``, ``[ 1, 2 ]`` as ``[1, 2]``). So the parser reads the
indentation off the text first and dumps with that, and the configuration keeps the text it
was read from: an untouched configuration is written back as that text, and an edited one
as that text with only the lines that changed replaced.

A text can hold several documents, as payu's manifests do. The parser splits it where
ruamel.yaml says each document ends and reads each part as a text of its own, so that each
document keeps its own text, and the stream is written back as those texts one after the
other.

A key that a mapping repeats, which YAML does not allow, is read where it has the same
value each time, as some diagnostic tables of the ACCESS configurations list a field
twice. Readers that take such a text differ on which value it has, ruamel.yaml the first
and PyYAML the last, so they agree only where the two are the same in type and tag too,
and so are the keys, which ``==`` does not tell (``1 == 1.0 == True``). Nothing is written
from the lines that repeat a key in a block mapping, so they are kept out of matching the
dump to the text, and left out of it once an edit changes the key, which they would give
two values.
"""

from __future__ import annotations

import copy
import difflib
import errno
import math
import os
import re
import stat
import sys
import tempfile
from collections.abc import Callable, Mapping
from functools import partial
from io import StringIO
from itertools import pairwise
from pathlib import Path
from typing import Any, TypeVar

from ruamel.yaml import YAML, CommentedMap
from ruamel.yaml.comments import Comment, CommentedBase, CommentedKeyMap, CommentedSet, Format, TaggedScalar
from ruamel.yaml.constructor import RoundTripConstructor
from ruamel.yaml.events import DocumentEndEvent, DocumentStartEvent
from ruamel.yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode
from ruamel.yaml.representer import RoundTripRepresenter
from ruamel.yaml.scalarbool import ScalarBoolean

_T = TypeVar("_T")
# What undoes a change made to a configuration for a dump.
_Undo = Callable[[], object]

# Indentation used where the text does not show it, e.g. a file with no nested mapping or
# no block sequence. A sequence's dash is indented by two, as in the ACCESS configurations.
DEFAULT_INDENT = {"mapping": 2, "sequence": 4, "offset": 2}

# A trailing comment: a "#" preceded by whitespace, as YAML defines one.
_TRAILING_COMMENT = re.compile(r"\s+#.*$")

# What ruamel.yaml writes differently from the text it read, besides the spacing: the spaces
# inside the brackets of a flow collection, the case of a boolean, and a null value.
_FLOW_BRACKET_SPACES = re.compile(r"(?<=[\[{]) +| +(?=[\]}])")
_BOOLEAN = re.compile(r"(?<![\w.])(?:True|TRUE|False|FALSE)(?![\w.])")
_NULL_VALUE = re.compile(r"([:-]) (?:null|Null|NULL|~)(?= #|$)")

# The rest of a line, and the line break that ends it, as YAML breaks lines.
_REST_OF_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)")


# ruamel.yaml's scalar types, which keep how a value is written, and the type each is.
_SCALAR_TYPES = ((ScalarBoolean, bool), (bool, bool), (int, int), (float, float), (str, str))


def _identity(data: Any) -> Any:
    """Return what tells *data* apart from every value that a reader takes for another.

    ``==`` takes ``1``, ``1.0`` and ``true`` for one value, and the repr of a collection
    leaves out its tag, so a scalar is its type and repr, and a collection its tag too.
    """
    if isinstance(data, TaggedScalar):
        return TaggedScalar, data.tag.value, data.value
    tag = data.tag.value if isinstance(data, CommentedBase) else None
    if isinstance(data, Mapping):
        return Mapping, tag, tuple((_identity(key), _identity(value)) for key, value in data.items())
    if isinstance(data, (list, tuple)):
        return list, tag, tuple(_identity(item) for item in data)
    if isinstance(data, CommentedSet):
        return CommentedSet, tag, frozenset(_identity(item) for item in data)
    for kind, base in _SCALAR_TYPES:
        if isinstance(data, kind):
            return base, repr(base(data))
    return type(data), data


def _end_row(node: Node) -> int:
    """Return the row after the last line a node is written on, or 0 if that is not known.

    ruamel.yaml places an empty value where the next token starts, and an alias where its
    anchor is, so a collection ends with the last of its keys or items.
    """
    if isinstance(node, ScalarNode) and node.value == "" and not node.style:
        return 0
    if isinstance(node, MappingNode) and not node.flow_style and node.value:
        key, value = node.value[-1]
        return max(key.start_mark.line + 1, _end_row(value))
    if isinstance(node, SequenceNode) and not node.flow_style and node.value:
        return _end_row(node.value[-1])
    return node.end_mark.line + (node.end_mark.column > 0)


class _RepeatedKeyConstructor(RoundTripConstructor):
    """The round-trip constructor, reading a key written again with the value it has.

    It records the rows of the text that a block mapping repeats a key on, value and all.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.repeated_rows: set[int] = set()  # The rows of the repeats read since cleared.

    def check_mapping_key(self, node: Any, key_node: Any, mapping: Any, key: Any, value: Any) -> bool:
        if key in mapping:
            first = next(each for each in mapping if each == key)
            if (_identity(first), _identity(mapping[first])) == (_identity(key), _identity(value)):
                if not node.flow_style:
                    start = key_node.start_mark.line
                    value_node = next(item for each, item in node.value if each is key_node)
                    self.repeated_rows.update(range(start, max(start + 1, _end_row(value_node))))
                return False
        return super().check_mapping_key(node, key_node, mapping, key, value)


def _round_trip_yaml(indent: dict[str, int] | None = None) -> YAML:
    """Return a round-trip ``YAML`` instance that changes nothing it does not have to.

    *indent* holds the ``mapping``, ``sequence`` and ``offset`` to dump with; ruamel.yaml's
    own defaults apply when it is ``None``.
    """
    yaml = YAML()
    yaml.Constructor = _RepeatedKeyConstructor
    yaml.preserve_quotes = True
    # Never fold a long line, such as a path, onto the next one.
    yaml.width = sys.maxsize
    if indent is not None:
        yaml.indent(**indent)
    return yaml


def _line_content(line: str) -> tuple[int, str]:
    """Split a line into the column its content starts at and the content itself.

    The content has no trailing comment and no sequence dash: in ``  - name: ocean`` it is
    ``name: ocean``, at column 4, which a nested mapping is indented from.
    """
    stripped = line.lstrip(" ")
    column = len(line) - len(stripped)
    if stripped.startswith("- "):
        item = stripped[1:].lstrip(" ")
        column += len(stripped) - len(item)
        stripped = item
    return column, _TRAILING_COMMENT.sub("", stripped).rstrip()


def guess_indent(text: str) -> dict[str, int]:
    """Read the indentation a YAML text uses for its mappings and block sequences.

    The mapping indent is taken from the first mapping nested under a bare key, and the
    sequence indent and dash offset from the first block sequence nested under one, all
    relative to the column of that key -- which is how ``YAML.indent`` takes them. A block
    sequence may put its dashes in the key's own column, so an offset of zero counts too.
    Whatever the text does not show falls back to ``DEFAULT_INDENT``, so the result always
    has its ``mapping``, ``sequence`` and ``offset`` keys.
    """
    found: dict[str, int] = {}
    key_column = None  # Column of the previous line's key, if it was a bare key.
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        column, content = _line_content(line)
        dash_column = len(line) - len(line.lstrip(" "))
        if key_column is not None:
            if stripped.startswith("- ") and dash_column >= key_column and "sequence" not in found:
                found["offset"] = dash_column - key_column
                found["sequence"] = column - key_column
            elif not stripped.startswith("-") and dash_column > key_column and "mapping" not in found:
                found["mapping"] = column - key_column
        if len(found) == len(DEFAULT_INDENT):
            break
        # Only a key with nothing after its colon can have a mapping or sequence below it.
        key_column = column if content.endswith(":") and ": " not in content else None

    return {**DEFAULT_INDENT, **found}


def _line_key(line: str) -> str:
    """Return a line as ruamel.yaml would write it, as far as the line alone shows that.

    Two lines with the same key are the same line of the configuration, written by different
    hands: the one in the text, and the one ruamel.yaml writes for it.
    """
    key = " ".join(line.split())
    key = _FLOW_BRACKET_SPACES.sub("", key)
    key = _BOOLEAN.sub(lambda match: match.group().lower(), key)
    return _NULL_VALUE.sub(r"\1", key)


def _indent(line: str) -> int:
    """Return the column a line's content, or its sequence dash, starts at."""
    return len(line) - len(line.lstrip(" "))


def _text_column(column: int, row: int, dumped: list[str], source: dict[int, int], text: list[str]) -> int:
    """Return the text's column for a line the dump writes at *column*, inserted at *row*.

    It moves as the text moves the nearest line above *row* in the old dump, never one being
    inserted, that is no deeper and has a match; a shallower line with none leaves it as is.
    """
    for k in range(min(row, len(dumped)) - 1, -1, -1):
        line = dumped[k]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        above = _indent(line)
        if above <= column and k in source:
            return _indent(text[source[k]]) + column - above
        if above < column:
            break
    return column


def _changes(old: list[str], new: list[str]) -> list[tuple[str, int, int, int, int]]:
    """Return the ``difflib`` opcodes that turn the lines *old* into the lines *new*."""
    # the lines both start and end with are left out, as difflib would otherwise match a
    # changed line to an unchanged one written the same way, and rewrite the unchanged one
    n = min(len(old), len(new))
    head = next((k for k in range(n) if old[k] != new[k]), n)
    tail = next((k for k in range(n - head) if old[-1 - k] != new[-1 - k]), n - head)
    matcher = difflib.SequenceMatcher(None, old[head : len(old) - tail], new[head : len(new) - tail], False)
    return [(tag, i1 + head, i2 + head, j1 + head, j2 + head) for tag, i1, i2, j1, j2 in matcher.get_opcodes()]


def _patch(text: str, before: str, after: str, repeats: frozenset[int]) -> str | None:
    """Return *text* with the change from *before* to *after* made to it, or None.

    *before* and *after* are what ruamel.yaml writes for the configuration as it was
    read and as it is now, so they differ in the lines that changed and nowhere else. Each
    line of *before* is matched to the line of *text* it was written from, never one of the
    rows in *repeats*, which repeat a key and are written from nothing, and the lines that
    changed are replaced there, at the indentation the text uses around them. The
    lines that did not change stay as the text writes them. None means a changed line could
    not be matched.

    A changed line keeps the text's indentation but the dump's spacing within the line,
    so an edit inside nested block sequences (``- - a``) gives a text that does not read.
    Where the dump writes several lines the same way (``- True`` and ``- true``), two edits
    near them, or one of them added or removed, can replace one that did not change. The
    lines written end as the text's do, and a text with no final newline is given none.
    """
    newline = "\r\n" if "\r\n" in text else "\r" if "\r" in text and "\n" not in text else "\n"
    # a text with no final newline is given one to insert lines after, taken off at the end
    missing = not text.endswith(("\n", "\r"))
    if missing:
        text += newline
    lines, dumped, new = (part.splitlines(keepends=True) for part in (text, before, after))

    # the line of the text each line of the dump was written from. Where every line matches
    # the one in its place, difflib would find them all as one block, but by a search whose
    # time grows as the square of how often a line repeats, as ``hashes:`` does in every
    # entry of a manifest
    dumped_keys, text_keys = ([_line_key(line) for line in part] for part in (dumped, lines))
    text_keys = [None if row in repeats else key for row, key in enumerate(text_keys)]
    if dumped_keys == text_keys:
        blocks = [(0, 0, len(text_keys))]
    else:
        blocks = difflib.SequenceMatcher(None, dumped_keys, text_keys, False).get_matching_blocks()
    source = {i + k: j + k for i, j, size in blocks for k in range(size)}

    changes = _changes(dumped, new)
    # from the last change to the first, so that the rows of the text yet to change stay put
    for tag, i1, i2, j1, j2 in reversed(changes):
        if tag == "equal":
            continue
        if i1 < i2:
            rows = [source.get(i) for i in range(i1, i2)]
            if None in rows or rows != list(range(rows[0], rows[0] + len(rows))):
                return None
            start, end = rows[0], rows[-1] + 1
        elif i1 == 0:
            start = end = 0
        elif i1 - 1 in source:
            start = end = source[i1 - 1] + 1
        else:
            return None
        if tag == "replace" and i2 - i1 == j2 - j1:
            # each line takes the place of the line it changed from, indented as that one is
            columns = [
                _indent(lines[source[i1 + k]]) + _indent(line) - _indent(dumped[i1 + k])
                for k, line in enumerate(new[j1:j2])
            ]
        else:
            columns = [_text_column(_indent(line), i1, dumped, source, lines) for line in new[j1:j2]]
        # ruamel.yaml ends a line with "\n", but a comment with the "\r\n" it was read
        # with, so each line is ended as the text ends its lines
        lines[start:end] = [
            " " * max(column, 0) + line.lstrip(" ").rstrip("\r\n") + newline
            for column, line in zip(columns, new[j1:j2], strict=True)
        ]
    patched = "".join(lines)
    return patched.removesuffix(newline) if missing else patched


def _comparable(data: Any) -> Any:
    """Return *data* as ``==`` can compare it, a tagged scalar as its tag and value.

    ruamel.yaml's ``TaggedScalar`` defines no ``__eq__``, so two loads of one are unequal,
    and a NaN equals no other. A key may be a flow sequence or mapping, a tuple and a
    ``CommentedKeyMap``, and a ``!!set`` is a ``CommentedSet``: each may hold one.
    """
    if isinstance(data, dict):
        return {_comparable(key): _comparable(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_comparable(item) for item in data]
    if isinstance(data, tuple):
        return tuple(_comparable(item) for item in data)
    if isinstance(data, CommentedKeyMap):
        return frozenset((_comparable(key), _comparable(value)) for key, value in data.items())
    if isinstance(data, CommentedSet):
        return frozenset(_comparable(item) for item in data)
    if isinstance(data, TaggedScalar):
        return (TaggedScalar, str(data.tag), data.value)
    if isinstance(data, float) and math.isnan(data):
        return (float, "nan")
    return data


def _reads_as(text: str, config: CommentedMap) -> bool:
    """Return whether *text* reads as the same data as *config*."""
    try:
        return _comparable(_round_trip_yaml().load(text)) == _comparable(config)
    except Exception:  # a text that does not even read is not the configuration
        return False


def _head(text: str, marker: bool) -> str:
    """Return the comments and directives before the ``---`` that starts *text*'s document.

    With *marker*, that ``---`` follows them, on a line of its own. Nothing stands before a
    document that no ``---`` starts.
    """
    start = next(event for event in _round_trip_yaml().parse(text) if isinstance(event, DocumentStartEvent))
    if not start.explicit:
        return ""
    return text[: start.start_mark.index] + ("---\n" if marker else "")


def _prepare_comments(data: Any, seen: set[int], owners: dict[int, Any], taken: list[_Undo]) -> None:
    """Clear the marks on the comments all through *data*, and take out those not to write.

    *seen* holds the collections reached, so that one reached twice, by an alias or by
    holding itself, is prepared once. *owners* maps each comment before the first entry of a
    collection to the first collection written after it. What is changed for the dump goes
    into *taken*, as a function that undoes it once the configuration is written.
    """
    if not isinstance(data, (dict, list)) or id(data) in seen:
        return
    seen.add(id(data))
    comments = getattr(data, Comment.attrib, None)
    records = comments.items if comments is not None else {}
    # ruamel.yaml clears the collection's own record, so only those of its keys or items
    # are cleared here: in the lists of the comments before a key, an item or a value,
    # which hold the comments it marks
    for record in records.values():
        for entry in record:
            if isinstance(entry, list):
                for token in entry:
                    token.reset()
    for key, child in data.items() if isinstance(data, dict) else enumerate(data):
        if isinstance(child, (dict, list)):
            record = records.get(key) if isinstance(data, dict) else None
            _take_comments(record, child, owners, taken)
        _prepare_comments(child, seen, owners, taken)


def _take_comments(record: list[Any] | None, value: Any, owners: dict[int, Any], taken: list[_Undo]) -> None:
    """Take out for a dump the comments before the first entry of *value* not to be written.

    Those of an empty collection, from the *record* of the key holding it and from its own,
    which ruamel.yaml writes with the ``[]`` or ``{}`` after them at the start of a line;
    the collection is given no style too. And those in the record that belong to another
    collection, as an alias's target's do once the key holds something else, which
    ruamel.yaml writes again or not at all.
    """
    if not value and isinstance(value, CommentedBase):
        own = getattr(value, Comment.attrib, None)
        if own is not None and own.comment and own.comment[1]:
            taken.append(partial(own.comment.__setitem__, 1, own.comment[1]))
            own.comment[1] = None
        # Given no style, as an empty collection assigned has, it is written in flow style,
        # the comment on the key's line after its ``[]`` or ``{}``. In block style, as read,
        # the comment comes first and the ``[]`` or ``{}`` starts the next line.
        if value.fa.flow_style() is False:
            taken.append(partial(setattr, value, Format.attrib, value.fa))
            setattr(value, Format.attrib, Format())
    if record is None or len(record) < 4 or not record[3]:
        return
    # An empty collection claims no comment, which another key may hold the target of.
    kept = [token for token in record[3] if value and owners.setdefault(id(token), value) is value]
    if len(kept) < len(record[3]):
        taken.append(partial(record.__setitem__, 3, record[3]))
        # None rather than nothing: a sequence written after an empty list of comments
        # starts on the key's line
        record[3] = kept or None


def _read_back(dumped: str) -> str:
    """Return *dumped*, what ruamel.yaml writes for a configuration, if it reads.

    Otherwise the error is raised with a note saying so, as when the ``yaml`` it was written
    with puts the first key of a mapping in a sequence further in than the others.
    """
    try:
        _round_trip_yaml().load(dumped)
    except Exception as error:
        error.add_note("ruamel.yaml writes the configuration as a text that does not read")
        raise
    return dumped


def _copy_comments(original: Any, copied: Any, memo: dict[int, Any], seen: set[int]) -> None:
    """Give each collection in *copied* a copy of its original's comments, made with *memo*.

    ruamel.yaml copies each collection's comments on their own, so a comment that two
    records share, as an alias's target and its key do, becomes two in a deep copy. *seen*
    holds the collections reached, as for ``_prepare_comments``.
    """
    if not isinstance(original, (dict, list)) or id(original) in seen:
        return
    seen.add(id(original))
    comments = getattr(original, Comment.attrib, None)
    if comments is not None:
        setattr(copied, Comment.attrib, copy.deepcopy(comments, memo))
    pairs = (
        ((original[key], copied[key]) for key in original)
        if isinstance(original, dict)
        else zip(original, copied, strict=True)
    )
    for child, copied_child in pairs:
        _copy_comments(child, copied_child, memo, seen)


def _dump(data: CommentedMap, yaml: YAML | None) -> str:
    """Return *data* as *yaml* writes it, or with ruamel.yaml's defaults if it is None."""
    # ruamel.yaml marks a comment it writes before a collection, so as not to write it
    # twice, and the next dump clears the mark through the collection's own record of its
    # comments. A comment before the first entry of a nested collection is written from the
    # record of the key that holds the collection, though, which is the same list only as
    # the text was read: in a deep copy, or once another collection has taken the key's
    # place, nothing clears the mark, and the dump leaves the comment out, or writes the
    # sequence after it as text that does not read. So every mark is cleared first, and the
    # comments it cannot write where they stand are taken out for the dump, as is the style
    # of an empty collection.
    taken: list[_Undo] = []
    _prepare_comments(data, set(), {}, taken)
    output = StringIO("")
    try:
        (yaml if yaml is not None else _round_trip_yaml()).dump(data, output)
    finally:
        for undo in reversed(taken):
            undo()
    return output.getvalue()


def _read_file(path: str | os.PathLike[str], parse: Callable[[str], _T]) -> _T:
    """Return what *parse* makes of the text of the file at *path*, as ``load`` says."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        text = stream.read()
    try:
        return parse(text)
    except Exception as error:
        error.add_note(f"while reading {path}")
        raise


def _write_file(path: str | os.PathLike[str], text: str, follow_symlinks: bool, atomic: bool) -> None:
    """Write *text* as UTF-8 to the file at *path*, as ``save`` says."""
    data = text.encode("utf-8")
    target = Path(path).resolve()
    if not target.is_file():
        # Nothing to replace: a new file, or no regular file at all, as /dev/stdout is.
        if not follow_symlinks and Path(path).is_symlink() and not Path(path).exists():
            # A link to nothing is not followed to make its target: a new file replaces it.
            Path(path).unlink()
        Path(path).write_bytes(data)
        return
    if os.access(target, os.R_OK) and target.read_bytes() == data:
        return
    # What is replaced: the file a link at *path* points to, or else the link itself.
    place = target if follow_symlinks else Path(path).parent.resolve() / Path(path).name
    if place == target and not os.access(target, os.W_OK):
        # Replacing a file takes leave of its directory only; writing it, of the file.
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    try:
        handle, name = tempfile.mkstemp(dir=place.parent, prefix=f".{place.name}.")
    except PermissionError:
        if atomic or place != target:
            # Writing over the file in place is not atomic, and would write through a link.
            raise
        target.write_bytes(data)
        return
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        mode = stat.S_IMODE(target.stat().st_mode)
        if place != target:
            # What takes a link's place is the caller's own file, to read and write.
            mode |= stat.S_IRUSR | stat.S_IWUSR
        temporary.chmod(mode)
        temporary.replace(place)
    finally:
        # Gone once it has taken the old file's place: still there only after a failure.
        temporary.unlink(missing_ok=True)


class YAMLConfig(CommentedMap):
    """Class to store a YAML configuration.

    The configuration is the round-trip loaded CommentedMap itself, so every change made to
    it, through any of the mapping methods, is in what ``__str__`` writes out.

    ``YAMLParser`` turns the CommentedMap it loads into a YAMLConfig by reassigning its
    class, which keeps everything ruamel.yaml recorded about it. That only works while the
    two classes have the same layout, so this class must not define ``__slots__``.

    A configuration read from a text is written back out as that text, with only the lines
    that changed replaced, so that the lines that did not change keep the indentation, the
    spacing and the spelling of the text, which ruamel.yaml would write its own way. That
    text is checked to read as the configuration does, a tagged scalar compared by its tag
    and value, and the whole configuration is written out by ruamel.yaml instead when it
    does not, or when a changed line cannot be placed in it. ruamel.yaml does not write the
    comments and directives that stand before the ``---`` starting the document, nor that
    ``---``, so the text's are put before what it writes, as long as the whole still reads
    as the configuration: under a ``%YAML 1.1`` directive, a value written for YAML 1.2 may
    not. A collection emptied in place is written as ``[]`` or ``{}`` after its key, as an
    empty one assigned is, followed by the comment on the key's line, and without the
    comment before its first entry until it has an entry again: ruamel.yaml would write
    either comment first and the ``[]`` or ``{}`` at the start of the line after it.
    Whatever ruamel.yaml writes whole, for a configuration read from a text or not, is read
    back, and the error raised if it does not read, as when ``yaml`` offsets a sequence's
    dashes so far that a mapping in it starts further in than its other keys.

    A key that the text writes more than once, which YAML does not allow, keeps the lines
    that repeat it through other edits. Once it is changed or deleted, the change is made
    where the key is first written, and the lines that repeat a key, this one or another,
    are left out, as they would give it two values, or keep it.

    A document of a stream, as ``YAMLParser.parse_all`` reads it, is written out with the
    ``---`` that starts it and the ``...`` that ends it where its text has them, by
    ruamel.yaml too, so that the documents of the stream stay apart.

    What ruamel.yaml writes for the text as read is worked out by the first ``str()`` and
    kept. A representer registered with ruamel.yaml after that rewrites the lines it
    changes, as a changed setting of ``yaml`` does, even where nothing was edited; one
    registered before the first ``str()`` leaves the text as it is.

    Attributes:
        yaml (YAML | None): The instance the configuration is written back out with. One
            with ruamel.yaml's default indentation when ``None``. A setting changed on it
            after parsing, such as ``explicit_start``, rewrites the lines it changes.
    """

    yaml: YAML | None = None
    _text: str | None = None  # The text the configuration was read from, if any.
    # The rows of that text that repeat a key with the value it has, which nothing is read
    # from, as ``_RepeatedKeyConstructor`` records them.
    _repeats: frozenset[int] = frozenset()
    # Whether that text starts the document with "---" and ends it with "...", as the
    # parser sets ``explicit_start`` and ``explicit_end`` for a document of a stream.
    _explicit: tuple[bool, bool] = (False, False)
    # What ruamel.yaml writes for that text as read, once ``__str__`` has worked it out.
    # It depends on the text and ``_explicit``, so it is copied along with them, and on
    # ruamel.yaml's representers as they are registered at the first ``__str__``.
    _before: str | None = None

    def __str__(self) -> str:
        dumped = _dump(self, self.yaml)
        if self._text is None:
            return _read_back(dumped)
        # the configuration as it was read, written as the parser set it up to be, shows
        # what has changed: the data, or the settings of ``yaml``
        if self._before is None:
            read = _round_trip_yaml(guess_indent(self._text))
            read.explicit_start, read.explicit_end = self._explicit
            self._before = _dump(_round_trip_yaml().load(self._text), read)
        before = self._before
        if dumped == before:
            return self._text
        patched = _patch(self._text, before, dumped, self._repeats)
        if patched is not None and _reads_as(patched, self):
            return patched
        if self._repeats:
            # A key the text repeats was changed or deleted, which the repeat would undo.
            lines = self._text.splitlines(keepends=True)
            text = "".join(line for row, line in enumerate(lines) if row not in self._repeats)
            patched = _patch(text, before, dumped, frozenset())
            if patched is not None and _reads_as(patched, self):
                return patched
        # ruamel.yaml writes neither what stands before the document's "---" nor, unless
        # ``explicit_start`` is set, the "---" itself. A document of ``parse_all`` has it
        # set for a "---", so one it does not write was taken out.
        head = _head(self._text, not self._explicit[0] and not dumped.startswith("---"))
        if head and _reads_as(head + dumped, self):
            return head + dumped
        return _read_back(dumped)

    def save(self, path: str | os.PathLike[str], *, follow_symlinks: bool = True, atomic: bool = False) -> None:
        """Write the configuration to the file at *path*, as ``str`` gives it.

        The path is always given: a configuration does not remember the file it was read
        from. The text is written as UTF-8, with the line endings the configuration holds.

        A file that already holds the text is not written at all. Any other is replaced
        whole or not at all: the text is written to a new file beside it, given its mode
        and flushed to the disk, which then takes its place, so that a failed write, as on
        a full disk, leaves the file as it was. A symbolic link is followed, and the file it
        points to replaced, unless *follow_symlinks* is false: the link itself is then
        replaced by the new file, and the file it pointed to left as it was, even one the
        caller may not write; the new file has its mode, with leave for its owner to read
        and write it. A link to no file is replaced by a new file too, rather than followed
        to make one. Any other file the caller may not write is refused, as writing it would
        be. Other hard links to the file go on holding the old text, and the new file
        belongs to whoever saves it. A path that is no regular file, such as
        ``/dev/stdout``, and a file in a directory where no new file can be made, are
        written over in place instead; a link that is not followed, or a file when *atomic*
        is true, is refused in such a directory.

        Args:
            path (str | os.PathLike[str]): The file to write, replaced if it exists.
            follow_symlinks (bool): Whether a symbolic link at *path* is followed, and the
                file it points to replaced, or replaced itself. A configuration kept in a
                repository may need the second: the edit then stays in the repository,
                rather than reaching a file outside it that others share.
            atomic (bool): Whether a file that cannot be replaced whole, because no new file
                can be made in its directory, is refused rather than written over in place,
                which a failed write can leave cut short.

        Raises:
            OSError: If the file cannot be written.
            YAMLError: If the text ruamel.yaml writes for the configuration does not read,
                as ``str`` raises it. The file is then left as it was.
        """
        # Written out first, so that a configuration that cannot be leaves the file alone.
        _write_file(path, str(self), follow_symlinks, atomic)

    def __deepcopy__(self, memo: dict[int, Any]) -> YAMLConfig:
        """Override method so that a comment the original shares is shared in the copy."""
        copied = super().__deepcopy__(memo)
        _copy_comments(self, copied, memo, set())
        return copied

    def copy_attributes(self, t: Any, memo: Any = None) -> Any:
        """Override method so that a copy is written back out like the original."""
        t.yaml = self.yaml
        t._text = self._text
        t._repeats = self._repeats
        t._explicit = self._explicit
        t._before = self._before
        return super().copy_attributes(t, memo)


# ruamel.yaml finds the representer of an object by its exact type, so a subclass of
# CommentedMap needs registering too. Otherwise dumping it falls through to the representer
# for unknown objects, whose error message calls __str__, which dumps it again, and so on.
RoundTripRepresenter.add_representer(YAMLConfig, RoundTripRepresenter.represent_dict)


class YAMLStream(tuple[YAMLConfig, ...]):
    """Class to store the documents of a YAML text, in order.

    ``YAMLParser.parse_all`` returns one. Each document is a ``YAMLConfig``, read from its
    own part of the text and edited as the configuration ``YAMLParser.parse`` returns is.
    The stream is written out as the text of each document in turn, so a stream that has not
    changed is written back as it was read, separators and all, and an edit changes only the
    lines it changes, in the document it changes.

    The stream is a tuple: its documents can be edited, but not added, removed or reordered,
    since the text that parts two documents is in the text of one of them.
    """

    def __str__(self) -> str:
        return "".join(str(document) for document in self)

    def save(self, path: str | os.PathLike[str], *, follow_symlinks: bool = True, atomic: bool = False) -> None:
        """Write the stream to the file at *path*, as ``str`` gives it.

        The file is written as ``YAMLConfig.save`` writes a configuration: as UTF-8, not at
        all if it already holds the text, and otherwise replaced whole or not at all.

        Args:
            path (str | os.PathLike[str]): The file to write, replaced if it exists.
            follow_symlinks (bool): Whether a symbolic link at *path* is followed, and the
                file it points to replaced, or replaced itself.
            atomic (bool): Whether a file that cannot be replaced whole, because no new file
                can be made in its directory, is refused rather than written over in place.

        Raises:
            OSError: If the file cannot be written.
            YAMLError: If the text ruamel.yaml writes for a document does not read, as
                ``str`` raises it. The file is then left as it was.
        """
        _write_file(path, str(self), follow_symlinks, atomic)


class YAMLParser:
    """Wrapper class to the ruamel.yaml parser."""

    def __init__(self) -> None:
        self.parser = _round_trip_yaml()

    def parse(self, stream: str) -> YAMLConfig:
        """Parse the given text.

        A text of several documents is refused, with the ``ComposerError`` of ruamel.yaml:
        ``parse_all`` reads it. A key that a mapping repeats, which YAML does not allow, is
        read where it has the same value each time, of the same type and tag, and refused
        otherwise, with the ``DuplicateKeyError`` of ruamel.yaml.

        Args:
            stream (str): The text to parse.

        Returns:
            YAMLConfig: The configuration, written back out as the text with only the lines
                that change replaced.

        Raises:
            TypeError: If the top level of the text is not a mapping.
        """
        # ruamel.yaml goes on reading with the version of a "%YAML" directive it read, in a
        # text that does not start with "---"
        self.parser.version = None
        self.parser.constructor.repeated_rows.clear()
        config = self.parser.load(stream)
        if not isinstance(config, CommentedMap):
            raise TypeError(f"The top level of a YAML configuration must be a mapping, not {type(config).__name__}")
        config.__class__ = YAMLConfig
        config.yaml = _round_trip_yaml(guess_indent(stream))
        config._text = stream
        config._repeats = frozenset(self.parser.constructor.repeated_rows)
        return config

    def parse_all(self, stream: str) -> YAMLStream:
        """Parse every document of the given text, in order.

        A text can hold several documents, each begun with ``---`` or ended with ``...``, as
        payu's manifests do: a header, then the files and their hashes. ``parse`` refuses
        such a text. Here each document is parsed from its own part of the text, as
        ``parse`` parses a text that holds it alone. A part runs to the end of the line
        holding the ``...`` that ends its document, if it has one, or else to where the next
        document begins. What sits between two documents, such as comments and directives,
        belongs to one of them, and is written back out with it, as long as the text still
        reads as the document.

        ruamel.yaml reports an error in the syntax of the text at its place in the text, but
        one in what a document holds, such as a key written twice with two values, at its
        place in the document's part.

        Args:
            stream (str): The text to parse.

        Returns:
            YAMLStream: The documents, each written back out as its part of the text with
                only the lines that change replaced.

        Raises:
            TypeError: If the top level of a document is not a mapping, or the text holds
                no document.
        """
        # A YAML of its own, as reading a directive changes the version of the one reading.
        events = [
            event
            for event in _round_trip_yaml().parse(stream)
            if isinstance(event, (DocumentStartEvent, DocumentEndEvent))
        ]
        # Each part ends where a line starts, so a line added at the start of the next one
        # is a line of its own: a document without "..." ends where the next one begins.
        ends = [
            _REST_OF_LINE.match(stream, end.end_mark.index).end() if end.explicit else end.end_mark.index
            for end in events[1:-1:2]
        ]
        bounds = [0, *ends, len(stream)]
        # Not the documents of ruamel.yaml's load_all: one can differ from what its part
        # reads as alone (a blank line before "---"), which __str__ compares it with.
        documents = YAMLStream(self.parse(stream[start:end]) for start, end in pairwise(bounds))
        for document, start, end in zip(documents, events[::2], events[1::2], strict=True):
            document._explicit = (start.explicit, end.explicit)
            document.yaml.explicit_start, document.yaml.explicit_end = document._explicit
        return documents

    def load(self, path: str | os.PathLike[str]) -> YAMLConfig:
        """Read the file at *path* and parse its text.

        The file is read as UTF-8, and its line endings are kept as they are, so that a file
        with Windows line endings is written back with them.

        Args:
            path (str | os.PathLike[str]): The file to read.

        Returns:
            YAMLConfig: The configuration, as ``parse`` returns it for the text of the file.

        Raises:
            OSError: If the file cannot be read. Any error ``parse`` raises for its text is
                raised as it is, with a note naming the file.
        """
        return _read_file(path, self.parse)

    def load_all(self, path: str | os.PathLike[str]) -> YAMLStream:
        """Read the file at *path* and parse every document of its text.

        The file is read as ``load`` reads it.

        Args:
            path (str | os.PathLike[str]): The file to read.

        Returns:
            YAMLStream: The documents, as ``parse_all`` returns them for the text of the
                file.

        Raises:
            OSError: If the file cannot be read. Any error ``parse_all`` raises for its text
                is raised as it is, with a note naming the file.
        """
        return _read_file(path, self.parse_all)
