# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Parser for Rose configuration files.

Rose configures the suites that Cylc runs, such as those of the UK Met Office Unified Model,
in files like ``rose-suite.conf`` and ``rose-app.conf``. The format is described here:

<https://metomi.github.io/rose/2019.01.8/html/api/configuration/rose-configuration-format.html>

It is a modified INI format. This grammar follows what ``ConfigLoader.load`` in
``rose/config.py`` of Rose 2019.01 reads, which says more than the page:

- A setting is ``KEY=VALUE``, its key holding no whitespace and no equals sign. The value is
  the rest of the line, trimmed, and may hold anything, an equals sign or a ``#`` included.
  ``KEY=`` gives the empty string.
- A value goes on over the indented lines that follow it. Rose trims each of them, drops one
  equals sign it starts with, and joins it to the value after a line break. A blank or
  comment line between them adds nothing and does not end the value.
- A line whose first character other than a blank is ``#`` is a comment. A ``#`` anywhere
  else is part of a value. The comments that open the file, up to its first blank line or
  setting, are the file's, and the comments right above a header are its section's.
- ``[NAME]`` starts a section, which runs until the next one: nothing closes it. The
  settings above the first section belong to no section.
- ``!`` or ``!!`` before a key or a section name marks it ignored, by the user or by a
  program.
- A section written twice holds the settings of both, and a key written twice keeps its last
  value. This holds whatever the marks of each header or key: the one written last says
  whether Rose uses the section or the key.

Every value is text. Rose gives a setting no type, and the same text means different
things in different sections: ``[jinja2:suite.rc]`` holds Jinja2 expressions, a
``[namelist:...]`` section Fortran values, and ``[env]`` shell text. So a value reads as the
string Rose reads, and a string is written as given: ``'P1M'`` keeps its quotes, which are
part of a Jinja2 string. ``KEY=`` reads as ``None``.

The marks of an ignored setting or section are part of its key: ``!!MAIN_IOS_NPROC`` and
``MAIN_IOS_NPROC`` are two keys. This means that a setting Rose ignores is never mistaken
for one it uses, and a new key copied from an ignored neighbour does not take on its marks.
The cost is that a file holding both ``KEY=`` and ``!KEY=`` reads as two keys, where Rose
reads one, in the state written last. ``RoseConfig``, which the parser returns, is the dict
with the methods that read and change that state: ``active`` gives what Rose uses, and
``enable`` and ``ignore`` rewrite the marks of a key where it stands. A section written as
both ``[NAME]`` and ``[!NAME]`` is two keys too, each holding the settings of its own
blocks. The ``active`` of either reads the settings of them all, as Rose does, and its
``enable`` and ``ignore`` change a setting in whichever block writes it last.

Four things Rose reads are refused: the empty header ``[]``, which takes Rose back to the
settings of no section, a header with blanks before it, blanks inside the brackets, and a
setting whose key starts with ``[``, such as ``[a]=1``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from access.config.config_dict import Config
from access.config.grammar_contract import BLOCK_RULE, KEY_BLOCK, KEY_NULL, KEY_VALUE, START_RULE
from access.config.parser import ConfigParser


class RoseConfig(Config):
    """A Rose configuration, or a section of one: a ``Config`` that knows the ignore marks.

    The keys are as the file writes them, marks included, and everything a ``Config`` does
    works on them. The methods here take a name with or without marks, and say or change
    whether Rose uses it.
    """

    def _written(self, key: str) -> tuple[str, list[str]]:
        """Return the name of *key* without its marks, and the keys that write that name.

        There is more than one when the file writes the name in several states. They are in
        the order they are last written in, across every block of a section's name, so the
        last is the one Rose reads.
        """
        name = key.lstrip("!")
        return name, [held for held, _ in self._merged().file_order() if held.lstrip("!") == name]

    def active(self) -> dict[str, Any]:
        """Return the settings and sections that Rose uses, under their names.

        An ignored setting or section is left out. A name the file writes in more than one
        state is in the state written last, as Rose reads it. A section is returned as it
        is, and says what Rose uses of it through its own ``active``.

        Rose reads every block the file writes under a section's name as one section, in
        the state of the header written last, whatever the marks of the others. The
        ``active`` of a section reads them so too: it gives the settings of every block of
        its name, in the order of the file, and a setting written in more than one of them
        is in the state and has the value it is written with last.

        Returns:
            dict[str, Any]: The value of each setting in use, and each section in use.
        """
        settings = self._merged()
        last = {key.lstrip("!"): key for key, _ in settings.file_order()}
        return {name: settings[key] for name, key in last.items() if name == key}

    def _sections(self) -> tuple[Config, list[str]] | None:
        """Return the configuration holding this section, and its sections of this name.

        ``None`` where the name is written in one state only, and for a configuration that
        is no section of the one holding it: that of a whole file, or a section deleted.
        """
        if self._parent is None:
            return None
        parent, key = self._parent
        if dict.get(parent, key) is not self:
            return None
        name = key.lstrip("!")
        keys = [held for held, value in dict.items(parent) if held.lstrip("!") == name and isinstance(value, Config)]
        return (parent, keys) if len(keys) > 1 else None

    def _merged(self) -> RoseConfig:
        """Return the section as Rose reads it, with the blocks of its name in other states.

        That is this configuration itself where there are none (``_sections``).
        """
        sections = self._sections()
        if sections is None:
            return self
        parent, keys = sections
        return type(self)(parent._store.merged_child(keys))

    def _holder(self, written: list[str]) -> Config:
        """Return the section of this name whose blocks write the last of *written* last.

        That is this one where it is the only section of its name, or *written* is empty.
        """
        sections = self._sections()
        if sections is None or not written:
            return self
        parent, keys = sections
        return dict.__getitem__(parent, parent._store.block_writing_last(keys, written[-1]))

    def enable(self, key: str, value: str | None = None) -> None:
        """Make a setting or a section one that Rose uses, where it stands.

        An ignored one loses its marks and keeps its place, its value and its comments. A
        name the file writes in more than one state is left written once, where it was
        written last. In a section whose name is written in more than one state, that is in
        whichever of its blocks the setting is written last, as ``active`` reads them, and a
        setting none of them writes is added to this one.

        Args:
            key (str): The name, with or without marks.
            value (str | None): The value to give the setting. ``None`` keeps the one it
                has. With a value, a setting the configuration does not have is added.

        Nothing changes unless all of it can: the value is written first, into the setting
        as the file writes it now, and the marks are removed only once it has been.

        Raises:
            KeyError: If the configuration has no such setting or section, and no *value*
                was given to add one with.
            TypeError: If a value is given for a section, or -- as
                ``UnsupportedEntryError`` -- if the format cannot write it.
            ValueError: If the name is a section written in more than one state.
        """
        name, written = self._written(key)
        if not written and value is None:
            raise KeyError(key)
        self._check_one_state(written, name)
        holder = self._holder(written)
        if value is not None:
            holder[written[-1] if written else name] = value
        self._keep_last(written, name, holder)

    def ignore(self, key: str, mark: str = "!") -> None:
        """Make a setting or a section one that Rose ignores, where it stands.

        It keeps its place, its value and its comments. A name the file writes in more than
        one state is left written once, where it was written last. In a section whose name
        is written in more than one state, that is in whichever of its blocks the setting is
        written last, as ``active`` reads them.

        Args:
            key (str): The name, with or without marks.
            mark (str): ``"!"`` for a setting ignored by the user, the default, or ``"!!"``
                for one ignored by a program.

        Raises:
            KeyError: If the configuration has no such setting or section.
            ValueError: If *mark* is neither ``"!"`` nor ``"!!"``, or the name is a section
                written in more than one state.
        """
        if mark not in ("!", "!!"):
            raise ValueError(f"A Rose ignore mark is '!' or '!!', not {mark!r}")
        name, written = self._written(key)
        if not written:
            raise KeyError(key)
        self._check_one_state(written, name)
        self._keep_last(written, mark + name, self._holder(written))

    def _check_one_state(self, written: list[str], name: str) -> None:
        """Refuse a section written in more than one state: settling it would delete one."""
        if len(written) > 1 and any(isinstance(self.get(held), Config) for held in written):
            raise ValueError(f"The section '{name}' is written in more than one state: {written}")

    def _keep_last(self, written: list[str], key: str, holder: Config) -> None:
        """Leave the last of the keys *written* for a name, in *holder*, renamed to *key*.

        The others, in every section of this one's name, are what Rose reads over, and go.
        """
        sections = self._sections()
        for section in [self] if sections is None else [dict.__getitem__(sections[0], k) for k in sections[1]]:
            for earlier in written:
                if earlier in section and (section is not holder or earlier != written[-1]):
                    del section[earlier]
        if written and written[-1] != key:
            holder.rename(written[-1], key)


class RoseConfParser(ConfigParser):
    """Rose configuration file parser.

    Reads and edits ``rose-suite.conf``, ``rose-app.conf`` and the other files Rose writes
    in the same format. A section is a block, and the settings of no section are at the top
    level. Every value is a string.

    A new setting at the top level is written above the first section, since a section runs
    until the next one. A new section is written after the last one.
    """

    @property
    def config_class(self) -> type[RoseConfig]:
        """The class of the configuration and of each section: ``RoseConfig``.

        Returns:
            type[RoseConfig]: ``RoseConfig``.
        """
        return RoseConfig

    @property
    def entry_templates(self) -> Mapping[tuple[str, str], str]:
        """The text of a new setting, at the top level and in a section, and of a section.

        A new section starts with a blank line, as Rose writes one, to part it from what is
        above it. Once a section is there to copy, it is parted as that one is.

        Returns:
            Mapping[tuple[str, str], str]: Templates for an entry.
        """
        return {
            (START_RULE, KEY_VALUE): "{key}={value}\n",
            (START_RULE, KEY_NULL): "{key}=\n",
            (START_RULE, KEY_BLOCK): "\n[{key}]\n",
            (BLOCK_RULE, KEY_VALUE): "{key}={value}\n",
            (BLOCK_RULE, KEY_NULL): "{key}=\n",
        }

    @property
    def grammar(self) -> str:
        return r"""
// "start" must be a non-transparent rule: the root node is the container that new entries
// are added to, and a transparent rule collapses away for a single-entry file. The settings
// of no section come first, as nothing closes a section.
start: opening* line* section* last_line?
?line: key_value | key_null | comment | blank_line

// The comments that open the file, up to its first blank line or setting, are the file's,
// as Rose gives them to the root of the configuration: they stay where they are when the
// first section is deleted, and a new setting of no section goes below them.
opening.3: COMMENT -> comment

// The blank lines and the comments right above a header belong to its section, as Rose
// associates them, so a new section is parted from the one above as that one is, and a
// section deleted takes its comments with it. The comments that open the file are the
// exception, being the file's. The line "parse" adds to the end of the file
// stays at the top level, so a new section goes above it and the file keeps its last line
// break. The priorities say which rule takes such a line where both could.
section: gap* heading* "[" name "]" line_end block -> key_block
// Spelled out rather than reusing "line*": Lark would share one helper rule between
// "start" and "block", which is then no plain repetition, and deleting the last setting of
// a section would delete the section.
block: (key_value | key_null | comment | blank_line)*

key_value: key eq ws* rose_text line_end
key_null: key eq line_end
// The whitespace before "=" belongs to a rule of its own, so that the reconstructor writes
// it back on the side of "=" it came from.
eq: ws* "="

gap.2: ws* NEWLINE
heading.2: COMMENT -> comment
last_line.3: ws* NEWLINE

// A key holds no whitespace and no "=", and does not start with "[" or "#", which open a
// header and a comment. A section name holds no bracket and no line break, and has no
// blanks at either end.
key: KEY
KEY: /[^\s=\[#][^\s=]*/
name: NAME -> key
NAME: /[^\s\[\]](?:[^\[\]\r\n]*[^\s\[\]])?/

// A value: the rest of the line, then any indented line that continues it, with the blank
// and comment lines between them. The value may also start on an indented line.
rose_text: ROSE_TEXT
ROSE_TEXT: _TEXT _CONTINUATION* | _CONTINUATION+
_TEXT: /\S(?:[^\r\n]*\S)?/
_CONTINUATION: /(?:\r?\n[ \t]*(?:#[^\r\n]*)?)*\r?\n[ \t]+[^\s#](?:[^\r\n]*\S)?/

// A comment takes its line break, so that a new section copied from one headed by a
// comment does not keep an empty line where the comment was.
comment: COMMENT
COMMENT: /[ \t]*#[^\n]*\n/
blank_line: ws* NEWLINE
line_end: ws* NEWLINE

%import config.ws
%import config.NEWLINE
"""
