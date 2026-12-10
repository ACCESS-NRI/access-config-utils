# Adding a parser

Do you need to read a configuration format that the package does not support? You can add a parser
for it. A parser is a subclass of `ConfigParser` that declares two things: a
[Lark](https://lark-parser.readthedocs.io/) grammar of the format, and the text of the first entry
of each kind that it can write. Everything else is inherited: reading the parse tree into a dict,
writing it back, editing values, adding keys and resizing lists. This works because the grammar
follows a naming contract. The shared code finds the entries and the values by the names of the
rules that hold them. In this tutorial we write a small parser, and then look at the contract and at
the steps for adding a parser to the package.

Note that a format that a library already reads and writes, as YAML and JSON are, does not need a
grammar. Wrap the library instead, as `yaml_config` and `json_config` do, and give the wrapper the
same `parse` and `str`.

## A first parser

We start with a complete parser, for files of `key = value` lines with `#` comments:

```python
from collections.abc import Mapping

from access.config.grammar_contract import KEY_LIST, KEY_VALUE, START_RULE
from access.config.parser import ConfigParser


class KeyValueParser(ConfigParser):
    """Parser for files of ``key = value`` lines, with ``#`` comments."""

    @property
    def grammar(self) -> str:
        return """
start: lines*

?lines: key_value
      | key_list
      | empty_line

key_value: key eq ws* value line_end
key_list: key eq ws* value (ws* "," ws* value)+ line_end
eq: ws* "="

?value: integer
      | float
      | string

empty_line: line_end
line_end: (comment | ws*) NEWLINE

%import config.key
%import config.integer
%import config.float
%import config.string
%import config.comment
%import config.ws
%import config.NEWLINE
"""

    @property
    def entry_templates(self) -> Mapping[tuple[str, str], str]:
        return {
            (START_RULE, KEY_VALUE): "{key} = {value}\n",
            (START_RULE, KEY_LIST): "{key} = {value}, {value}\n",
        }
```

Like any of the parsers of the package, it reads a file, writes it back, edits it and adds keys. Let
us try it on a short text:

```python
text = "# run settings\nsteps = 100  # per run\nname = 'test'\n"
config = KeyValueParser().parse(text)
print(dict(config), str(config) == text)

config["steps"] = 200
config["dt"] = 1800.0
config["layout"] = [4, 2]
print(str(config))
```

This prints the dict and the result of the round trip, and then the text after our edits:

```text
{'steps': 100, 'name': 'test'} True
# run settings
steps = 200  # per run
name = 'test'
dt = 1800.0
layout = 4, 2
```

It also refuses what its grammar cannot write, and says what it can write. Our grammar has no
logical values, so we try to add one:

```python
from access.config import UnsupportedEntryError

try:
    config["restart"] = True
except UnsupportedEntryError as error:
    print(error)
```

This prints:

```text
This format cannot store True as 'restart' here: there is no way to write a key_value in 'start' with this value (value types this format writes: ['float', 'integer', 'string'])
```

## The grammar contract

The shared code looks for the names below. They are defined once, in
[`grammar_contract`](../api/internals/grammar.md#access.config.grammar_contract). A parser imports
its constants (`START_RULE`, `KEY_VALUE` and the rest) instead of spelling the names out.

- **The entries.** Every assignment is a rule that is named after its category, or aliased to it
  with `->`. The categories are `key_value` for one value, `key_list` for two or more, `key_block`
  for a block of entries, and `key_null` for a key with no value. Aliasing is the normal case,
  because a format may write one category in several ways: `rfile_key_value: ws* key ":" ws* value
  line_end -> key_value`.
- **The key.** The rule that holds a key is named `key`, and its first child is the token with the
  text of the key. `config.lark` has a `key` rule that suits most formats. A format whose keys can
  contain other characters defines its own, as `field_table` does for keys with hyphens and slashes.
  This rule alone decides which names are allowed, because a new key is checked against it.
- **The values.** A scalar is written with one of the *value-type rules* registered in
  `VALUE_TYPE_HANDLER_REGISTRY`, each with a single token. These are `integer`, `float`, `double`,
  `complex`, `logical`, `bool`, `string`, `fortran_string`, `identifier` and `path`, together with
  the more particular ones that the formats of the package need. They are all in `config.lark`. A
  rule with any other name is not a value. A format can define a value-type rule of its own, under a
  registered name, as `fortran_nml` and `rose_conf` do.
- **The blocks.** A `key_block` holds its entries in a rule *named* `block`, and not in one aliased
  to it, because a new entry of a block is parsed with `block` as the start symbol. A block may have
  nothing to close it, as a Rose section runs until the next header. The shared code then writes a
  new entry that is not a block above the first block, so there is nothing for the parser to do.
  Write out the alternatives of such a `block` rather than repeating an expression of `start`:
  Lark would share one helper rule between the two, `block` would not be a plain repetition, and
  deleting the last entry of a block would delete the block.
- **The start rule.** The top-level rule is named `start`, and it is not transparent: write
  `start:`, never `?start:`. A transparent rule with one child is inlined away, so a file with a
  single entry would have no container for a new entry to go in.
- **Whitespace.** Whitespace that has to survive a round trip is captured in the `ws` rule, and
  never discarded with `%ignore`. The whitespace before an `=` goes into a rule of its own, together
  with the `=`. This is the `eq` rule of our parser. The reason is that Lark drops anonymous
  literals from the tree. With `ws* "=" ws*`, the tree would record which spaces exist, but not on
  which side of the `=` each one was. The reconstructor would then move them, and write `A= 1` back
  as `A =1`.
- **Comments and blank lines** need an alternative of their own in the line rule, otherwise the
  reconstruction drops them. In our parser this is `empty_line`, with `comment` (`#`) from
  `config.lark`. For `!` comments, use `fortran_comment`.
- **Distinguishable rules.** Two rules aliased to the same category must have different children.
  The reconstructor picks the rule that it writes a node with by the children of the node, after
  Lark has dropped the anonymous punctuation. Punctuation that tells two syntaxes apart is therefore
  kept in a rule of its own, as `assign: "="` is in `nuopc_config`.

`parse` adds a newline to the text, so a grammar can assume that every line ends with one. Terminals
and rules are imported from `config.lark` one at a time, with `%import config.<name>`. Lark renames
an imported terminal (`CNAME` becomes `config__CNAME`), which only matters to code that looks at
`token.type`.

The order of the alternatives of `?value` decides how a value is *read*. Put the more specific rules
first, because `identifier` and `path`, for instance, both match bare words. How a *new* value is
written is decided separately, by the order of `VALUE_TYPE_HANDLER_REGISTRY`, among the rules that
the grammar admits. A format with `logical` therefore writes `.true.` and one with `bool` writes
`True`, with nothing for the parser to do. A parser cannot change that order. If a format insists on
a particular spelling, put it in a template or in a value-type rule of its own.

## Templates of new entries

A new entry is written as a copy of the nearest entry of its kind. The first entry of a kind has
nothing to copy, so it is written from the `entry_templates` of the parser. This property maps a
container rule and an entry category to the text of the entry, with markers:

- `{key}` for the key;
- `{keys:SEP}` for every key of a chain, separated by `SEP`. The Fortran `a%b = 1` is `{keys:%} =
  {value}`, which is one template for a key path of any depth;
- `{value}` for a value. The template of a list has two, and the text between them is the separator,
  which is repeated for longer lists.

The whitespace at the start of a template is its own indentation. Where the file has an entry above,
the indentation of that entry replaces it. For example, the NUOPC template of a table row starts
with a single space before `{key} = {value}`, and the first row of a table is written with it. A
block is written empty, as `"{key}%\n%{key}\n"` in MOM6, and its entries are added to it afterwards.

Declare a template for every kind of entry that the grammar can write. A kind with no template and
no entry to copy raises `UnsupportedEntryError`. The tests check that the parsers of the package
declare one for every kind.

## The other properties

Six more properties have defaults. Override them where the defaults do not fit:

- `algorithm`: the parsing algorithm that Lark builds the grammar for. `"earley"`, the default,
  takes any grammar. `"lalr"` is far faster on a long file, but it takes only a grammar written for
  it. See [Choosing the algorithm](#choosing-the-algorithm) below.
- `key_case`: `"keep"`, the default, for a format whose keys are case-sensitive. Use `"upper"` or
  `"lower"` for a format whose reader matches names in any case, as Fortran (`"upper"`) and the FMS
  field manager (`"lower"`) do.
- `block_rules`: the rules that hold the entries of a block, `("block",)` by default. A format with
  blocks written with one component on each line, such as the derived types of Fortran, also lists
  the rule that holds them. A key added to such a block is written as a line that carries its whole
  key path.
- `repeated_blocks`: what a block written twice means. With `"merge"`, the default, it is read as
  one block that holds both. With `"separate"`, each is kept as a block of its own, in a
  `ConfigBlockList`. This is for a format whose reader stops at the first block of a name, as the
  `READ` of Fortran does.
- `repeated_keys`: which entry of a key written twice is read. With `"last"`, the default, each
  entry is read over the ones before it. With `"first"`, the first is read, an edit writes to it,
  and the later ones are left as they are. This is for a format whose reader looks a key up by its
  first occurrence, as ESMF does with the label of a Resource File. Either way, deleting the key
  deletes every entry.
- `null_values`: what a null means after an earlier entry of its key. With `"replace"`, the
  default, the later entry wins, and a valueless one reads as `None`. With `"keep"`, a null leaves
  the value as the earlier entry wrote it, and an edit writes to that entry. This is for a format
  whose null value leaves a variable unchanged, as a Fortran namelist's does.

## Choosing the algorithm

Lark can build the parser of a grammar in two ways, and the `algorithm` property says which.

`"earley"` is the default. An Earley parser takes any grammar. Where a text can be read in several
ways, it follows all of them until the rest of the file leaves only one. You can therefore write the
grammar as the format is described and leave a choice open, such as whether a comma ends a list or
carries it on. The price is time, which grows with the number of readings that are open at once. For
a file of a few hundred lines this does not matter.

`"lalr"` reads the file once, and decides on each token as it comes. This is much faster: the
namelists of the UM atmosphere in ACCESS-ESM1.6, a file of 129 KB, take about 40 seconds to parse
with Earley and about 0.3 seconds with LALR. In return, the next token alone has to settle every
choice, which a grammar written for Earley rarely does. `FortranNMLParser` is the one parser of the
package that uses LALR.

Start with Earley. Move a format to LALR only when its files are long enough for the time to matter,
and expect to rewrite the grammar when you do. The grammar in `fortran_nml` shows what this takes:

- **The lexer looks ahead where the parser cannot.** After a value, a blank may be followed by one
  more value of the list or by the next assignment: `x = 1 2` and `x = 1 y = 2`. The parser has to
  know which it is when it reads the blank. The grammar therefore has several terminals for a blank.
  The one that carries a list on, `WS_MORE`, is a regular expression with a lookahead that asks for
  a value. Each terminal has a rule that is aliased to the same name (`ws_more: WS_MORE -> ws`), so
  the parse tree is the one that a single terminal would give, and the shared code needs nothing.
- **Terminals need priorities.** The lexer of Earley tries every terminal that the parser can use at
  a place. The lexer of LALR takes the first that matches, in the order of their priorities. A
  terminal that matches the start of the text of another therefore needs the lower priority: `1.5`
  has to be tried as a real before its `1` is read as an integer.
- **Lark settles some choices silently.** Where a rule can end or go on with the same token, LALR
  has a *shift/reduce conflict*, and Lark goes on. Check that this is the reading you want for each
  one, and pin them with a test, as `test_the_conflicts_lark_settles_are_the_known_ones` does in
  `tests/test_fortran_nml.py`. Otherwise a later change to the grammar can add one that nobody
  sees. Where two rules can both end, there is a *reduce/reduce conflict*, and the grammar does not
  compile until one of the rules has a priority (`block.1`).
- **The trees must stay derivable.** An edit leaves a tree that the reconstructor still has to
  write, so a rule must derive every tree that an edit can leave, and not only the ones that parsing
  gives. For example, deleting an assignment between two commas leaves two `ws` nodes side by side.
  A `ws*` derives them, and a `ws?` does not.
- **A run of the same thing is a repetition.** LALR parses a rule that ends by calling itself
  (`_rest: "," assignment _rest?`) just as it parses a repetition (`("," assignment)*`). The
  reconstructor does not: it matches the children of a node against the rule of the node to write
  it back, and for a rule that calls itself the time grows much faster than the number of children.
  A line of 800 assignments took 8 seconds to write back with such a rule, and takes 1 second with
  the repetition.

Lark reports the conflicts that it settles in its log, at the `DEBUG` level. To see them, compile
the grammar with the logger of Lark set to that level:

```python
import logging

import lark

from access.config import FortranNMLParser
from access.config.grammar_compiled import compile_grammar

parser = FortranNMLParser()
lark.logger.setLevel(logging.DEBUG)
compile_grammar(parser.grammar, parser.algorithm)
```

This prints two lines for each conflict, in an order that changes from one run to the next: the
token, and the rule that could have ended there. Among them are these two:

```text
Shift/Reduce conflict for terminal NEWLINE: (resolving as shift)
 * <nml_line : assignment>
```

Here a line of a namelist group could end after an assignment, which would leave the line break to
be an empty line of its own, or go on to the line break. Lark goes on, so the line break belongs to
the line.

## Steps

1. **Collect real files first.** The product is an exact round trip. A grammar written from a
   description of the format misses the comment styles, continuation lines and stray whitespace that
   real files have. Keep samples of them as test fixtures.
2. **Write the module**, `src/access/config/<format>.py`, with the licence header, a docstring
   describing the format and citing its specification, and the parser class. `nuopc_config` sets
   the standard for the docstring.
3. **Export the parser** from `access/config/__init__.py`, in its imports and in `__all__`. Add it
   to the formats listed in the README and in the *Repository layout* section of `AGENTS.md`. In
   these pages, give it a page of its own under *Configuration files*, a row in the tables of the
   [home page](../index.md) and of [Reading and writing](../user-guide/reading-and-writing.md), and
   a `:::` block on the [Parsers](../api/parsers.md) page of the reference.
4. **Write its tests**, `tests/test_<format>.py`, which take the module to 100% coverage on their
   own:
    - a round trip of each sample file, and the dict it reads as;
    - edits of a scalar, an element of a list and a value in a block, asserting the whole text;
    - the addition of a key of every category that the format writes, at the top level and in a
      block, asserting the whole text. This pins the indentation, the separators and where the entry
      lands;
    - growing and shrinking a list;
    - the errors: malformed text, a change of type, a list too short, assigning to a block, and
      every value type or category the format cannot write;
    - a byte-exact test for each value type that the grammar admits. Value handlers are chosen by
      rule name, so an untested type is an untested code path;
    - the format's rows in `CANONICAL` (and `CHAIN_CANONICAL`, for chains) in `tests/conftest.py`,
      one per template it declares.

    Pair each byte-exact assertion with a check that the text parses back to the same dict. Several
    value types share a Python type, so a value can be written with exactly the expected text and
    still be read back as another type.

5. **Run the checks** in [Contributing](contributing.md#before-committing).

If the grammar does not parse a file, or a round trip differs, work through [Debugging a
grammar](debugging-grammars.md). Do not change the grammar by trial and error until it works.
