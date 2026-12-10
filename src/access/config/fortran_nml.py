# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Parser for Fortran namelists.

Fortran namelists allow format-free I/O of variables by key-value assignements. Initially
they were an extension to the languages, but became part of the standard in Fortran 90.

The grammar is written for Lark's LALR parser, which no other format here uses: a namelist
of the UM runs to thousands of lines, and Earley took most of a minute and over a gigabyte
to read one. LALR settles every choice on the next token, so what Earley left to the rest
of the line is settled by the lexer here, with terminals that look ahead. The comments in
the grammar say which reading each of them decides.
"""

from collections.abc import Mapping, Sequence

from access.config.grammar_contract import BLOCK_RULE, KEY_BLOCK, KEY_LIST, KEY_NULL, KEY_VALUE, START_RULE
from access.config.parser import ConfigParser


class FortranNMLParser(ConfigParser):
    """Fortran Namelist parser.

    Derived types, array qualifiers and repeat counts are all read. An array written with
    one-dimensional qualifiers is gathered into a single list, with a null wherever no entry
    wrote a position. A group may open with ``&`` or the older ``$`` and close with ``/``,
    ``&end`` or ``$end``. Values may be parted by commas or by blanks, a list may skip a
    position by writing nothing between two separators (``x = 1, , 3``), open with skipped
    positions (``x = , 2`` is ``[None, 2]``), end in them (``x = 1, ,`` is ``[1, None]``,
    the comma after the 1 ending it), or be nothing but them (``x = , ,`` is two nulls).
    Skipped positions may end a line and the list go on below it, each comma opening the
    next line a null more (``x = 1, ,`` above `` 3`` is ``[1, None, 3]``). A real may leave
    out the exponent letter before a signed exponent (``1+0`` is 1.0). The comma parting
    two values or two assignments may begin a line rather than end one, a comma may come
    before the first assignment of a group, and a blank may come before an array qualifier
    (``x (1) = 0.1``).

    A group written more than once is read as one block per occurrence rather than merged;
    see ``repeated_blocks``. An unqualified assignment over a longer entry overlays it from
    the first position, as Fortran does, so ``x = 1, 2`` then ``x = 3`` is ``[3, 2]``. A
    null leaves the value an earlier assignment in the group gave, as Fortran does too (see
    ``null_values``): ``x = 1, 2, 3`` then ``x = 4, , 6`` is ``[4, 2, 6]``, and ``x = 1``
    then ``x =`` is ``1``. An edit writes to the entry whose value it reads.

    A new component of a derived type is written as a line of its own, ``a%d = 1``, and a
    ``dict`` assigned to a new type as one such line per component, since a derived type is
    written no other way.

    A group whose body this cannot derive raises, rather than being read as the free text
    that may surround a group: a file that round-trips with a whole group missing from the
    configuration is worse than one that is refused. So does a group behind a byte-order
    mark, or behind a blank other than a space or a tab, such as a form feed. And so does
    an assignment that runs on from a value ending in a digit, a point or a quote, as in
    ``a = 3b = 2``: gfortran ignores that value or refuses the line, and after a digit the
    text would be written back with a blank that changes what gfortran reads. Where an edit
    leaves a key right after such a value, as a key added to a group closing on the line of
    its last value does, the key is written with a blank before it.

    Note: three qualifiers are not gathered, and keep their text in the key instead, so that
    two of them cannot be read as one: a multidimensional index (``v(1,2)``), an index on a
    derived type (``a(1)%b``), and one naming no positions at all (a stride of zero). Nor
    are character substrings implemented, nor a character value continued across lines, and
    a group has to be closed -- neither the next ``&`` nor a bare ``$`` ends it.

    Note: ``inf`` and ``nan`` are read as the floats they are, but cannot be written. Python
    spells them as bare words that no format reads back as a number, so assigning one raises
    ``UnsupportedEntryError``. Reading and round-tripping a file that contains one is fine,
    since its text is left alone.
    """

    @property
    def algorithm(self) -> str:
        """str: ``"lalr"``, a hundred times faster than Earley on a long namelist."""
        return "lalr"

    @property
    def key_case(self) -> str:
        """str: ``"upper"``, the case a namelist reads every name in."""
        return "upper"

    @property
    def block_rules(self) -> Sequence[str]:
        """Sequence[str]: Rules holding block contents: a namelist body and a derived type.

        A derived type is a block written one component per line rather than as a delimited
        body, so its contents rule is named separately. Keeping the two distinguishable is
        what tells a new key of a namelist, written in its body, from a new component of a
        derived type, which has no body to go in and is written as a line of the group
        carrying the type's name too: ``a%d = 1``, after the type's last line.
        """
        return (BLOCK_RULE, "dtype_body")

    @property
    def entry_templates(self) -> Mapping[tuple[str, str], str]:
        """Mapping[tuple[str, str], str]: The text of a new group and of a new assignment.

        A component of a derived type is a line of the group carrying the whole key path,
        ``a%b = 1``, which is what ``{keys:%}`` writes for a path of any depth.
        """
        return {
            (START_RULE, KEY_BLOCK): "&{key}\n/\n",
            (BLOCK_RULE, KEY_VALUE): "{keys:%} = {value}\n",
            (BLOCK_RULE, KEY_LIST): "{keys:%} = {value}, {value}\n",
            (BLOCK_RULE, KEY_NULL): "{keys:%} =\n",
        }

    @property
    def repeated_blocks(self) -> str:
        """str: ``"separate"`` -- a group written twice is two records, not one merge.

        Fortran's ``READ`` scans forward and stops at the first group of the name, so a
        program reading a group once sees the first occurrence and one reading it in a loop
        sees each in turn. Merging them would report a set of values no single ``READ``
        returns, so each occurrence is kept and handed out as its own block.
        """
        return "separate"

    @property
    def null_values(self) -> str:
        """str: ``"keep"`` -- a null leaves a variable as an earlier assignment set it.

        That is the standard's rule, which gfortran and f90nml follow: ``v = 1, 2, 3`` then
        ``v = 2*`` is still ``[1, 2, 3]``, within one group.
        """
        return "keep"

    @property
    def grammar(self) -> str:
        return _GRAMMAR


# What the lexer looks ahead for. The tree a namelist is read into holds the separators of a
# list inside the list, and whatever follows its last value outside it. After a value, the
# next token is a blank, a comma, a line break or a comment either way: "x = 1 2" and
# "x = 1 y = 2", "x = 1,\n 2" and "x = 1,\n y = 2". LALR has one token to decide on, so
# that token has to say which of the two it is: it is lexed as a terminal of its own where
# the list goes on. The lookaheads of those terminals are put together from these.

# What makes a name a key being assigned: an optional array qualifier, then "=", or the "%"
# of a derived type.
_ASSIGNED = r"[ \t]*(\([-+0-9:,\t ]*\)[ \t]*)?[=%]"
_KEY_AHEAD = rf"[A-Za-z_][A-Za-z0-9_]*{_ASSIGNED}"
# The first character of a value. A name being assigned is not one: "t" is a logical in
# "x = 1 t", and a key in "x = 1 t = 2".
_VALUE_AHEAD = rf"(?!{_KEY_AHEAD})[-+.0-9'\"(A-Za-z_]"
# A line that carries a list on: any commas it opens with, then a value.
_LIST_LINE_AHEAD = rf"[ \t]*(,[ \t]*)*{_VALUE_AHEAD}"
# What a comma inside a list is followed by: a value, another comma, or the end of a line
# that the next line carries on.
_LIST_AHEAD = rf"[ \t]*({_VALUE_AHEAD}|,|(![^\n]*)?\r?\n{_LIST_LINE_AHEAD})"
# What the comma ending a null is followed by where the list goes on to the next line: the
# end of its line, then a line opening with a comma or a value.
_NULL_ON_AHEAD = rf"[ \t]*(![^\n]*)?\r?\n[ \t]*(,|{_VALUE_AHEAD})"
# Where a bare word that is a value ends: not inside a longer word, and not as a key.
_WORD_END = rf"(?![A-Za-z0-9_])(?!{_ASSIGNED})"

_GRAMMAR = rf"""
// "start" must be a non-transparent rule: the root node is the container that new entries
// are added to, and a transparent rule collapses away for a single-namelist file.
//
// A file may hold no group at all, as f90nml reads one, and all of its text is then free
// text. Deleting every group of a file writes one, which has to be read back.
start: random_text? (namelist random_text?)*

// A group opens with "&" or the older "$", and closes with "/", "&end" or "$end" -- all four
// accepted by the compiler. A bare "$" as terminator is not: gfortran rejects it, so it is
// left out even though some readers take it. Each delimiter is a rule of its own rather than
// an alternation of literals, because Lark filters an anonymous literal out of the tree and
// the reconstructor would then have nothing to tell "&" from "$" -- rewriting one as the
// other. This is the same device as "separator" and "eq"; see grammar_contract.
//
// A comma may open the line of the first assignment too, as the f90nml-formatted CICE
// namelists write "  , histfreq = 'd'" below "&setup_nml", with comment or blank lines between
// them or not. It belongs to the group's opening, so deleting the first assignment leaves the
// comma opening the next line where it was. The comment and blank lines before such a comma
// are one terminal with it: as empty lines, they would be read as the body's before LALR saw
// the comma. The terminal is offered after every line end of a group, where it takes nothing
// else: no other line a comma opens may follow a comment or a blank line.
namelist: nml_start key (line_end (line_comma | lead_comma)? | line_comma)? block nml_end -> key_block
lead_comma: LEAD_COMMA -> line_comma
LEAD_COMMA.9: /([ \t]*(![^\n]*)?\r?\n)+[ \t]*,/
nml_start: ws* (amp_open | dollar_open)
amp_open: "&"
dollar_open: "$"
nml_end: ws_end* (slash_close | amp_close | dollar_close) line_end_closed
slash_close: "/"
amp_close: /&end/i
dollar_close: /\$end/i

// The blank before the delimiter that closes a group is lexed as a terminal of its own. A
// plain blank after the last value would be read as the one before a comma or a line break,
// and the delimiter then refused.
ws_end: WS_END -> ws
WS_END.5: /[ \t]+(?=\/|(?i:&end|\$end))/

// What follows the closing delimiter on its line. It is what "line_end" is, and a rule of
// its own all the same: LALR keeps one state for the end of a rule wherever the rule is
// used, and the lexer is offered every terminal that state may be followed by. A
// "line_end" shared with the body offered the body's terminals after a group too, where a
// "!" line was then lexed as a comment and not as free text.
line_end_closed: (fortran_comment | ws*) NEWLINE -> line_end

// The block contents rule must be *named* "block", not aliased to it, so that the name can
// be used as a Lark start symbol when parsing the text of a new entry.
//
// The line break after the name of the group is the group's own and not an empty line of
// its body. Before the closing delimiter the two readings are two reductions, and the
// priority chooses the empty body; anywhere else Lark goes on reading, which is the same
// choice.
block.1: (nml_line | empty_line)*

// The comma between two assignments may also open the line of the second, as CICE writes
// "  , year_init = 1" below the line before it. It ends the line above, as its separator
// does, so the line of an assignment deleted goes with it: left in the line before, the
// comma would stand between two line breaks, which no line derives. One terminal holds the
// comma and the blanks before it.
//
// A line may stop short of its line break, before "/" or another assignment, so
// "a = 1, b = 2" also reads as a line ending at the comma and a second line with no break
// before it, and deleting "b" would take the line break with it. Wherever a line may go on
// or stop, LALR has a shift/reduce conflict, which Lark settles by going on: it is one
// line, always. A test pins those conflicts, so that an edit to the grammar cannot add one
// unseen.
//
// The assignments a comma joins are a repetition, and not a rule that ends by calling
// itself: the reconstructor matches the children of a line against this rule to write it
// back, and over such a rule its time grows much faster than the line.
?nml_line: assignment (ws* "," assignment)* _line_tail?
_line_tail: ws* separator line_end?
          | line_end (line_comma line_end?)?
line_comma: LINE_COMMA
LINE_COMMA.6: /[ \t]*,/

?assignment: key_value | key_list | key_null | key_derived | wrapped_value | wrapped_list

// A derived-type component assignment: "a%b = 1" is the block "a" holding "b = 1", so it
// reuses the key_block machinery and nests for free ("a%b%c" is a block in a block).
// "dtype_body" holds exactly one assignment. Reusing the namelist's own "block" rule here
// instead would be greedy -- it swallows the lines that follow and mis-nests them.
key_derived: _kref ("%" | index "%" | ws index "%") dtype_body -> key_block
dtype_body: key_value | key_list | key_null | key_derived

// Two values may be parted by a comma, by a line break, or by whitespace alone: Fortran
// treats a blank as a value separator, and WW3's inputs use it throughout ("v = 1 2 3", and
// "MODEL(4)%FORCING = 'ocn' 'ocn' 'atm'"). A blank here and not a newline: a list that ran
// on across a line break with nothing between the values would swallow the line below it.
//
// A valueless assignment ends at its "=". A blank after it belongs to what follows: the
// indent of the next assignment, the blank before a comma, or the end of the line.
key_value: _lhs _rhs
key_list: _lhs (_rhs _list_item+ | (elided | null_on line_end_null)+ (_rhs _list_item* | last_null))
key_null: _lhs

// The value may also start on the line after the "=", which MOM6's test inputs do for their
// longer lists.
wrapped_value: _lhs line_end_more _rhs -> key_value
wrapped_list: _lhs line_end_more _rhs _list_item+ -> key_list

// Each value of a list after its first, with the separator before it. A list may be carried
// to the next line by a comma ending this one, or by one opening the next, which
// pft_params.nml writes: "x = 1.0" above " ,   3.0    , 4*1.0". Either way round it is one
// separator; a comma at both ends of the break is a skipped position, an "elided". Inlined,
// so that its children are the list's own, and the separator and the value one rule, so that
// a list ending in nulls (below) shares the comma before them with a list going on.
_list_item: line_break elided* _rhs
          | ws_more* separator_more (elided | null_on line_end_null)* (_rhs | last_null)
          | ws_more value
line_break: ws_more* separator_more line_end_more | line_end_more ws_more* separator_more

// What every assignment starts with, and a value with the blank before it. After the name,
// a blank is the one before the qualifier or the one before the "=": the alternatives are
// written out here, and in "key_derived", so that LALR need not close a rule before it has
// seen which.
_kref: ws_key* key
_lhs: _kref (eq | index eq | ws index eq)
_rhs: ws_more* value

// A list may also open with skipped positions, end in them, or be nothing but them: f90nml
// writes [None, 2] as "v = , 2" and [1, None] as "v = 1, ,", and the UM writes "v = , ,"
// for two nulls. Each comma ends the position before it, so "v = 1," is the 1 alone and
// each comma after it one null more, and after "=" the first comma ends a null. The comma
// ending the last null is a terminal with a lookahead: what follows it is the end of the
// line or of the group, or the next assignment. Another comma would let the same text read
// as a null fewer and a trailing separator, and a value would let it end a null in the
// middle of a list.
//
// A run of nulls may end a line, and the list go on below it: a comma opening the next line
// is a null more, as f90nml reads it, and a value the next position. The UM writes a long
// list of nulls over lines of commas, and f90nml wraps a list at its nulls. The comma
// before the break is a terminal of its own that looks ahead for such a line, and the comma
// ending the last null refuses one, so that no order between the two decides. The line end
// after it is a rule of its own, for the reason "line_end_closed" is: shared with the lines
// of the body, it had the lexer offer the terminals of a null after each of them, and read
// the comma opening a CICE line as one. The run is written out where it is used rather than
// named: a rule of its own would be closed before the value after it, on the blank that
// both a null and a value may start with, where LALR cannot yet tell which follows.
last_null: LAST_COMMA -> elided
LAST_COMMA.7: /[ \t]*,(?!{_NULL_ON_AHEAD})(?=[ \t]*([\r\n!\/&$]|{_KEY_AHEAD}))/
null_on: NULL_ON -> elided
NULL_ON.7: /[ \t]*,(?={_NULL_ON_AHEAD})/
line_end_null: (fortran_comment | ws*) NEWLINE -> line_end

// An array qualifier: "v(3)", "v(2:5)", "v(1:7:2)" or "v(1,2)". Deliberately one opaque
// token rather than a structured rule -- built out of "integer" nodes its numbers would be
// collected as part of the entry's values, since values are found by rule name. A blank may
// come between the name and the qualifier ("canst1   (  1 )", in pft_params.nml); it is
// written before the "index" node rather than in it, whose first child is the qualifier.
index: "(" INDEX_SPEC ")"
INDEX_SPEC: /[-+0-9:,\t ]+/

// The whitespace before "=" belongs to a rule of its own. Left as a bare "ws*" beside the
// "ws*" that follows "=", it is ambiguous which slot a single space falls in, and the
// reconstructor moves it: "A= 1" is written back as "A =1".
eq: ws* "="

// "n*v" is v repeated n times, and a bare "n*" is n null values. The count and the value it
// repeats are separate children, so the value is an ordinary value-type node that the usual
// handler reads -- the repetition is the only thing this rule adds.
?value: repeat | scalar
repeat: REPEAT_COUNT scalar?
REPEAT_COUNT.9: /[0-9]+\*/

?scalar: logical
      | integer
      | float
      | bare_exponent
      | double
      | complex
      | double_complex
      | fortran_string
      | fortran_identifier

// A list may skip a position by writing nothing between two separators: "v = 1, , 3" leaves
// the second element unset, which gfortran reports as the variable's previous value and this
// reads as the value an earlier assignment wrote there, else as a null, exactly like a
// position no indexed entry wrote. One "elided" node per position skipped, so the count
// survives into the tree.
elided: ws_more* separator_more

empty_line: line_end
line_end: (fortran_comment | ws*) NEWLINE
separator: ","

// A blank, a comma, a line break and a comment after which the assignment has more values.
// The lookahead is what tells each from the one that ends the assignment, and the alias
// gives it the node the other has: the tree does not say which terminal a node was read
// from, and the reconstructor writes either. The comment looks ahead for a bare "\n", its
// own text taking the "\r" of a line that ends in two characters.
//
// The priority puts each before the plain terminal that matches the same text, here and
// for the other terminals that look ahead. Lark tries the longer of two patterns first as
// it is, so most of these priorities change nothing today; they are there so that the
// order does not rest on the length of a pattern.
ws_more: WS_MORE -> ws
separator_more: COMMA_MORE -> separator
comment_more: COMMENT_MORE -> fortran_comment
line_end_more: comment_more NEWLINE -> line_end
             | ws_more NEWLINE -> line_end
             | NEWLINE_MORE -> line_end
WS_MORE.5: /[ \t]+(?={_VALUE_AHEAD}|,{_LIST_AHEAD}|\r?\n{_LIST_LINE_AHEAD})/
COMMA_MORE.5: /,(?={_LIST_AHEAD})/
NEWLINE_MORE.5: /\r?\n(?={_LIST_LINE_AHEAD})/
COMMENT_MORE.9: /[ \t]*![^\n]*(?=\n{_LIST_LINE_AHEAD})/

// The blank before a key, which is the indent of an assignment or what parts it from the
// one before it on the line. A plain blank is what is left: one before a comma that is not
// a list's, before the end of a line, or before an array qualifier.
ws_key: WS_KEY -> ws
WS_KEY.5: /[ \t]+(?={_KEY_AHEAD})/

// The name of a key, as "config.lark" has it, except where it would run on from a value
// ending in a digit, a point or a quote: "a = 3b = 2", "a = 1.b = 2", "a = 'x'b = 2". The
// blank before a key is optional, because a key may open a line, so nothing else keeps the
// two apart. gfortran ignores such a value or refuses the line, and after a digit the
// reconstructor writes a blank, which gfortran then reads as a separator: the line can be
// neither read as gfortran reads it nor written back as it was. A key after a ")", a "*"
// or an "=" stays one, as gfortran reads "(1.0,2.0)b = 2", "3*b = 2" and "a =b = 2", and
// those are written back whole. No word ends where a name begins: every word terminal
// looks ahead for the end of its word. A key that an edit leaves after a value is written
// with a blank before it, since the reconstructor writes each token where it can be lexed.
key: NAME
NAME: /(?<![0-9.'"])[A-Za-z_][A-Za-z0-9_]*/
ws: WS
WS: /[ \t]+/
NEWLINE: /\r?\n/

// A comment takes the blanks before it, so it comes before every terminal that is a blank.
fortran_comment: COMMENT
COMMENT.8: /[ \t]*![^\n]*/

// Free text between namelist groups. A line starting with a group delimiter is never part of
// it: without that, a group whose body the grammar cannot derive is quietly read as text
// instead, and the file round-trips with the whole group missing from the configuration. Both
// delimiters have to be excluded, or a "$" group is swallowed exactly as an "&" one once was.
// A delimiter counts after any whitespace but a line break, and after a byte-order mark: a
// file written with one would otherwise begin with free text holding its first group.
//
// "$" is excluded only when a name follows it, which is what makes it a group. WW3's inputs
// use a bare "$" as their own comment marker -- 884 lines of it in the namelists on hand --
// and those are ordinary free text.
//
// The priority is there to differ from that of the "$" opening a group. Lark folds a literal
// into a terminal of its own priority that matches the same text, and "$" was then lexed as
// free text wherever it stood.
random_text: (ANYTHING|NEWLINE)+
ANYTHING.1: /(?!(?:[^\S\n]|\ufeff)*&)(?!(?:[^\S\n]|\ufeff)*\$[A-Za-z])[^\n]+/

// The values. LALR's lexer takes the first terminal that matches, in the order of their
// priorities, where Earley tried every one the grammar had a use for. So the priorities
// put a terminal before the ones that match the start of its text, or all of it: a repeat
// count before every number, "1+0" and "1.5" before "1", a real before a double and a
// complex before a double complex, which "1.5" and "(1.0, 2.0)" also are, and a logical
// before a bare word. An integer and a double complex are the imported rules: with no
// priority, they come after all the others.

// Fortran writes an infinity or a not-a-number as a bare word. Read as one, rather than as
// the string "inf", which is what the bare-word rule below would otherwise make of it. A
// number with a "d" after it is no real: the lookahead leaves "1.5d0" whole, for "double".
float: REAL | IEEE
REAL.3: SIGNED_FLOAT /(?![0-9dD.])/
IEEE.4: /[-+]?(inf(inity)?|nan){_WORD_END}/i

// The exponent letter may be left out when the exponent carries a sign, so "1+0" is 1.0 and
// "5-1" is 0.5 -- confirmed against gfortran. A value-type rule of its own rather than a
// wider "float": the registry is keyed by rule name, so folding it in would teach every
// format's "float" a notation only this one can write.
bare_exponent: BARE_EXPONENT
BARE_EXPONENT.4: /[-+]?[0-9]+(\.[0-9]*)?[-+][0-9]+(?![A-Za-z0-9_.])/

double: DOUBLE_PRECISION
DOUBLE_PRECISION.2: SIGNED_DOUBLE
complex: COMPLEX
COMPLEX.3: CMPLX

// Fortran writes a logical as an optional dot, T or F, and an optional rest of the word: all
// of ".true.", "true", ".t.", ".t" and a bare "T" mean the same thing, in either case. This
// is defined here rather than imported, because "config.lark"'s narrower version is shared
// with nuopc.runconfig, where a bare "T" is a plain identifier.
// The lookahead is what keeps a bare logical from claiming the start of a name: after a
// continuation comma, "f_icedir" would otherwise read as .false. followed by "_icedir". It
// keeps it from claiming a key too: "t = 1" assigns to a variable named T.
logical: FTRUE | FFALSE
FTRUE.3: /\.?t(rue)?\.?{_WORD_END}/i
FFALSE.3: /\.?f(alse)?\.?{_WORD_END}/i

// An unquoted string value: CICE writes "runtype=continue", and the CESM data models write
// "import_data_fields = none". The lower priority leaves the spellings above to "logical",
// and the lookaheads stop it matching part of a word, or a key that is about to be assigned
// to. Defined here rather than imported because "config.lark"'s identifier is a bare CNAME,
// which would do both. Its priority is still above that of the name a key is.
fortran_identifier: BAREWORD
BAREWORD.1: /[A-Za-z_][A-Za-z0-9_]*{_WORD_END}/

%import config.integer
%import config.double_complex
%import config.fortran_string
%import config.SIGNED_FLOAT
%import config.SIGNED_DOUBLE
%import config.CMPLX
"""
