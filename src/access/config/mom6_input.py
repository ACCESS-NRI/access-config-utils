# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Parser for MOM6 parameter files.

The MOM6 parameter file format is described here:

<https://mom6.readthedocs.io/en/main/Runtime_Parameter_System.html#mom6-parameter-file-syntax>

It has similarities with a Fortran namelist, but with some notable differences:

 - no opening nor closing clauses ('&NAME' and '/')
 - usage of an override directive ('#override')
 - some character, like '*', are allowed in the MOM6 parameter files, but not in namelists
 - keys are case-sensitive

What is read follows ``MOM_file_parser.F90``, which is more lenient than the
specification: <https://github.com/mom-ocean/MOM6/blob/main/src/framework/MOM_file_parser.F90>.
It drops the blanks a line starts with, so an entry may be indented. A line opened by
``#override`` gives the parameter after it, so ``#override DT = 900.0`` is the key ``DT``.
It skips a line that names no parameter, such as ``&MOM_memory_nml``, which is kept here as
a comment is. It reads an unquoted word, which may hold dots as a file name such as
``ocean_hgrid.nc`` does and a ``*`` as the coordinate mode ``Z*`` does, as a string:
``GRID_CONFIG = mosaic`` is a ``str`` here too. A spelling of a logical (``true``, ``F``,
``T.``) is not one, since MOM6 reads a logical by Fortran's list-directed ``READ``. And it
skips C-style comments, which the configurations used by CESM and ACCESS-OM3 hold: after an
entry, ``/*`` makes the rest of the line a comment, and on a line with nothing before it,
the comment runs to the end of the first line holding ``*/``. So does one opened by the
first ``/*`` of a ``!`` comment with a line to itself, where no ``*/`` follows on the line.
A comment that no ``*/`` closes is refused, as MOM6 stops on it.

Note: a new string is still written in quotes, and an unquoted one is only written over with
another such word: by default, any other string raises ``TypeError``. MOM6 reads ``//`` as a
comment, which is not read here. A parameter given twice is read as its last line, where
MOM6 takes the one with ``#override``, and the ``#define`` and ``#undef`` forms are not
read. MOM6 stops on a line naming a parameter it reads that is no assignment, such as
``DT_THERM 3600.0``, which is skipped here, since which parameters MOM6 reads is not known.
"""

from collections.abc import Mapping

from access.config.grammar_contract import BLOCK_RULE, KEY_BLOCK, KEY_LIST, KEY_VALUE, START_RULE
from access.config.parser import ConfigParser


class MOM6InputParser(ConfigParser):
    """MOM6 input file parser.

    A line may open with ``#override``, as in a ``MOM_override`` file. The parameter's name
    is the key, and an edit keeps the directive. A new parameter is a copy of the nearest
    parameter of its kind above it, a single value or a list, so it is written with the
    directive only where that one has it, and without it where there is none to copy.
    """

    @property
    def entry_templates(self) -> Mapping[tuple[str, str], str]:
        """Mapping[tuple[str, str], str]: The text of a new parameter and of a new block."""
        return {
            (START_RULE, KEY_VALUE): "{key} = {value}\n",
            (START_RULE, KEY_LIST): "{key} = {value}, {value}\n",
            (START_RULE, KEY_BLOCK): "{key}%\n%{key}\n",
            (BLOCK_RULE, KEY_VALUE): "{key} = {value}\n",
            (BLOCK_RULE, KEY_LIST): "{key} = {value}, {value}\n",
        }

    @property
    def grammar(self) -> str:
        return """
// "start" must be a non-transparent rule: the root node is the container that new entries
// are added to, and a transparent rule collapses away for a single-entry file.
start: lines*

?lines: key_value
      | key_list
      | key_block
      | empty_line

// MOM6 drops the blanks a line starts with, so an entry may be indented. An "#override"
// before the key overrides the value another line or file gives the parameter. MOM6 reads
// the line as setting that key, so the directive is no part of the key here either.
key_value: ws* override? key eq ws* value line_end
key_list: ws* override? key eq ws* value (comma ws* value)+ line_end
override: OVERRIDE
OVERRIDE: /#override[ \\t]+/
key_block: ws* key "%" line_end block ws* "%" key line_end

// The whitespace before "=" belongs to a rule of its own. Left as a bare "ws*" beside the
// "ws*" that follows "=", it is ambiguous which slot a single space falls in, and the
// reconstructor moves it: "A= 1" is written back as "A =1".
eq: ws* "="
// The same for the blanks before a list's ",": "A = 1 ,2" would be written as "A = 1, 2".
comma: ws* ","

block: (key_value | key_list | empty_line)*

?value: bool
      | integer
      | float
      | string
      | mom6_word

// An unquoted word, which MOM6 reads as a string: "GRID_CONFIG = mosaic", a file name,
// "GRID_FILE = ocean_hgrid.nc", or "REGRIDDING_COORDINATE_MODE = Z*". MOM6 reads a logical
// by Fortran's list-directed READ, so a spelling of one (true, F, T.) is left out, as are
// "True" and "False", which are "bool". A "/" is never part of a word, since "/*" opens a
// comment.
mom6_word: MOM6_WORD
MOM6_WORD: /(?!(?i:t|f|true|false)\\.?(?![A-Za-z0-9_.*]))[A-Za-z_][A-Za-z0-9_.*]*/

// A C-style comment. After an entry, "/*" makes the rest of the line a comment. On a line
// with nothing before it, the comment runs to the end of the first line holding a "*/",
// all of that line included, as MOM6 skips it.
empty_line: (bang_comment|c_comment_lines|ws*) NEWLINE
          | unused line_end

// A line holding only a "!" comment. MOM6 opens a C-style comment at its first "/*" if no
// "*/" follows it on the line, and the comment runs to the end of the first line holding
// "*/", as one opened at the start of a line does. A "!" comment after an entry opens none.
bang_comment: BANG_COMMENT -> fortran_comment
BANG_COMMENT: /[ \\t]*!(?:[^\\n\\/]|\\/(?!\\*))*/ C_COMMENT_LINES?

// A line that is no entry, block line or comment, such as "&MOM_memory_nml", names no
// parameter, and MOM6 skips it with a warning. It stops on one naming a parameter it reads,
// which a grammar cannot know. Left out is what MOM6 reads in another way: "=" and "%",
// "define", "undef" and "#override " before any comment, a "/" opening a comment ("//",
// "/*"), a quote never closed, and a "&" or "\\" at the end, which joins the next line on.
unused: UNUSED -> comment
UNUSED: UNUSED_LEAD UNUSED_ITEM (/[ \\t]*/ UNUSED_ITEM)* /(?<![&\\\\])/
// The blanks the line starts with, where no directive comes before a comment.
UNUSED_LEAD: /[ \\t]*(?!(?:[^\\n!\\/]|\\/(?![\\/*]))*?(?:define|undef|#override[ \\t]))/
// A character that is no blank, "=", "%", "!" or quote, a "/" opening no comment, or a
// quoted string.
UNUSED_ITEM: /[^\\s=%!"'\\/]|\\/(?![\\/*])/
           | /"(?:[^\\n"=%!\\/]|\\/(?![\\/*]))*"/
           | /'(?:[^\\n'=%!\\/]|\\/(?![\\/*]))*'/
line_end: (fortran_comment|c_comment|ws*) NEWLINE
c_comment: C_COMMENT -> comment
C_COMMENT: /[ \\t]*\\/\\*[^\\n]*/
c_comment_lines: C_COMMENT_LINES -> comment
C_COMMENT_LINES: /[ \\t]*\\/\\*[\\s\\S]*?\\*\\/[^\\n]*/

%import config.key
%import config.bool
%import config.integer
%import config.float
%import config.string
%import config.fortran_comment
%import config.ws
%import config.NEWLINE
"""


class MOM6OverrideParser(MOM6InputParser):
    """MOM6 override file parser.

    It reads what ``MOM6InputParser`` reads, and writes a new parameter with ``#override``
    where no parameter of its kind, a single value or a list, is above it to copy, as in an
    empty ``MOM_override`` file. MOM6 stops when two lines without the directive give a
    parameter different values, so a plain line there would clash with the ``MOM_input`` it
    is meant to override.
    """

    @property
    def entry_templates(self) -> Mapping[tuple[str, str], str]:
        """Mapping[tuple[str, str], str]: The text of a new parameter and of a new block."""
        return {
            (START_RULE, KEY_VALUE): "#override {key} = {value}\n",
            (START_RULE, KEY_LIST): "#override {key} = {value}, {value}\n",
            (START_RULE, KEY_BLOCK): "{key}%\n%{key}\n",
            (BLOCK_RULE, KEY_VALUE): "#override {key} = {value}\n",
            (BLOCK_RULE, KEY_LIST): "#override {key} = {value}, {value}\n",
        }
