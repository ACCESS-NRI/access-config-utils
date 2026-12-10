# Copyright 2025 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for turning grammar text into the artefacts everything else works with.

Nothing is faked. The module's whole job is to build a ``Lark`` and a ``Reconstructor``, so
standing in for either would leave nothing to test -- and the one branch worth pinning, the
probe deciding whether ``block`` can be a second start symbol, is only observable in what
Lark accepts afterwards. The same goes for ``GrammarInfo``, the views over a compiled
grammar: it reads ``lark.rules``, which are lark's own objects, and the shapes that matter
are exactly the ones Lark invents, such as the ``__x_star_N`` helper behind a repetition.

The grammars are real, and as short as the question allows.
"""

import pytest
from lark import Lark, Token
from lark.exceptions import ConfigurationError
from lark.reconstruct import Reconstructor

from access.config.grammar_compiled import (
    GRAMMAR_DIR,
    CompiledGrammar,
    GrammarInfo,
    ParseContext,
    compile_grammar,
)

WITH_BLOCK = """
    start: entry*
    entry: key "<" block ">" -> key_block
    block: inner*
    inner: key "=" integer

    %import config.key
    %import config.integer
    %import common.WS
    %ignore WS
"""

WITHOUT_BLOCK = """
    start: entry*
    entry: key "=" integer -> key_value

    %import config.key
    %import config.integer
    %import common.WS
    %ignore WS
"""

# A name may not follow a quote: the shape of the Fortran key after a value.
LOOKS_BEHIND = r"""
    start: (word | quoted)*
    word: NAME
    quoted: QUOTED
    NAME: /(?<!')[a-z]+/
    QUOTED: /'[a-z]*'/

    %import common.WS
    %ignore WS
"""


@pytest.fixture(autouse=True)
def _isolate_the_cache():
    """Give every test a cache of its own, so none can see another's compiled grammar."""
    compile_grammar.cache_clear()
    yield
    compile_grammar.cache_clear()


class TestCompileGrammar:
    """Building the three artefacts, and reusing them."""

    def test_builds_the_parser_the_reconstructor_and_the_views(self) -> None:
        """Test that one call yields everything a parsed configuration needs."""
        compiled = compile_grammar(WITHOUT_BLOCK)

        assert isinstance(compiled, CompiledGrammar)
        assert isinstance(compiled.lark, Lark)
        assert isinstance(compiled.reconstructor, Reconstructor)
        assert isinstance(compiled.info, GrammarInfo)

    def test_resolves_imports_from_the_shared_grammar(self) -> None:
        """Test that ``%import config...`` finds ``config.lark`` beside the package."""
        assert (GRAMMAR_DIR / "config.lark").is_file()
        assert "key" in compile_grammar(WITHOUT_BLOCK).info.rules_by_origin

    def test_the_same_text_is_compiled_once(self) -> None:
        """Test the cache, since compiling costs far more than parsing with the result."""
        assert compile_grammar(WITHOUT_BLOCK) is compile_grammar(WITHOUT_BLOCK)

    def test_different_text_gets_its_own_result(self) -> None:
        """Test that the key is the grammar text, so two formats do not share a parser."""
        assert compile_grammar(WITHOUT_BLOCK) is not compile_grammar(WITH_BLOCK)

    @pytest.mark.parametrize("grammar", [WITH_BLOCK, "start: integer\n%import config.integer"])
    def test_builds_the_algorithm_asked_for(self, grammar: str) -> None:
        """Test that Lark is built for Earley unless LALR is asked for.

        A grammar with a ``block`` or a ``key`` rule is built twice, the other one once.
        """
        assert compile_grammar(grammar).lark.options.parser == "earley"
        assert compile_grammar(grammar, "lalr").lark.options.parser == "lalr"

    def test_each_algorithm_gets_its_own_result(self) -> None:
        """Test that the algorithm is part of the key: a text may be compiled for both."""
        assert compile_grammar(WITHOUT_BLOCK, "lalr") is compile_grammar(WITHOUT_BLOCK, "lalr")
        assert compile_grammar(WITHOUT_BLOCK, "lalr") is not compile_grammar(WITHOUT_BLOCK)


class TestReconstructor:
    """Writing a tree out so that each token lexes where it is written."""

    def test_a_token_refused_after_the_one_before_is_set_apart(self) -> None:
        """Test that a blank goes where lark would run a name on from a quote."""
        compiled = compile_grammar(LOOKS_BEHIND)
        tree = compiled.lark.parse("'x' y")

        assert Reconstructor(compiled.lark).reconstruct(tree) == "'x'y"
        assert compiled.reconstructor.reconstruct(tree) == "'x' y"
        assert compiled.lark.parse(compiled.reconstructor.reconstruct(tree)) == tree

    def test_a_token_taken_where_it_stands_is_written_as_lark_writes_it(self) -> None:
        """Test that only a refused token is set apart: a quote may follow a name."""
        compiled = compile_grammar(LOOKS_BEHIND)

        assert compiled.reconstructor.reconstruct(compiled.lark.parse("y 'x' z")) == "y'x' z"

    def test_a_token_its_terminal_would_not_match_anyway_is_left_alone(self) -> None:
        """Test that a key replaced by a marker, as a template is made, gets no blank."""
        compiled = compile_grammar(LOOKS_BEHIND)
        tree = compiled.lark.parse("'x' y")
        tree.children[1].children[0] = Token("NAME", "\x00K0\x00")

        assert compiled.reconstructor.reconstruct(tree) == "'x'\x00K0\x00"

    def test_a_postproc_runs_before_the_tokens_are_set_apart(self) -> None:
        """Test that lark's own hook still runs, on the tokens as the tree holds them."""
        compiled = compile_grammar(LOOKS_BEHIND)
        tree = compiled.lark.parse("'x' z y")

        written = compiled.reconstructor.reconstruct(tree, lambda items: [item for item in items if item != "z"])

        assert written == "'x' y"


class TestStartSymbols:
    """The probe deciding whether a grammar gets ``block`` as a second start symbol."""

    def test_a_grammar_with_a_block_rule_can_parse_one(self) -> None:
        """Test that an entry can be parsed in the container it will live in.

        Synthesised text goes back to Lark with ``block`` as the start symbol.
        """
        lark = compile_grammar(WITH_BLOCK).lark

        assert lark.parse("a=1", start="block").data == "block"

    def test_a_grammar_without_one_has_no_block_start_symbol(self) -> None:
        """Test that ``block`` is not declared for a format that has no such rule.

        Lark rejects a start symbol naming a missing rule, hence the probe.
        """
        lark = compile_grammar(WITHOUT_BLOCK).lark

        assert lark.parse("a=1", start="start").data == "start"
        with pytest.raises(ConfigurationError):
            lark.parse("a=1", start="block")

    def test_the_start_symbol_must_always_be_named(self) -> None:
        """Test the consequence of having more than one: Lark will not guess.

        Every ``parse`` call in the package passes ``start=`` for this reason.
        """
        with pytest.raises(ConfigurationError):
            compile_grammar(WITH_BLOCK).lark.parse("a<b=1>")


class TestParseContext:
    """The compiled grammar paired with what the parser class declares."""

    @pytest.fixture
    def ctx(self) -> ParseContext:
        """Return a context over a real compiled grammar."""
        return ParseContext(compile_grammar(WITHOUT_BLOCK), {("start", "key_value"): "{key}={value}"})

    def test_exposes_the_artefacts_of_its_grammar(self, ctx) -> None:
        """Test the three accessors, saving every caller a reach through ``.grammar``."""
        assert ctx.lark is ctx.grammar.lark
        assert ctx.reconstructor is ctx.grammar.reconstructor
        assert ctx.info is ctx.grammar.info

    def test_carries_what_the_parser_declared(self, ctx) -> None:
        """Test that the per-format settings travel with the grammar they apply to."""
        assert ctx.key_case == "keep"
        assert ctx.entry_templates == {("start", "key_value"): "{key}={value}"}

    @pytest.mark.parametrize(
        ("text", "accepted"),
        [
            pytest.param("a_b", True, id="identifier"),
            pytest.param("a-b", False, id="hyphen"),
            pytest.param("2fast", False, id="leading-digit"),
            pytest.param("", False, id="empty"),
            pytest.param(" a", False, id="ignored-whitespace"),
            pytest.param("a b", False, id="two-names"),
        ],
    )
    def test_accepts_key_asks_the_grammar(self, ctx, text, accepted) -> None:
        """Test that a name is valid when the format's ``key`` rule reads it back whole."""
        assert ctx.accepts_key(text) is accepted

    def test_accepts_key_follows_a_wider_key_rule(self) -> None:
        """Test that a format whose names hold hyphens and slashes accepts them."""
        grammar = """
            start: entry*
            entry: key "=" integer -> key_value
            key: NAME
            NAME: /[A-Za-z0-9_\\-\\/]+/
            %import config.integer
            %import common.WS
            %ignore WS
        """
        ctx = ParseContext(compile_grammar(grammar), {})

        assert ctx.accepts_key("horizontal-advection-scheme")
        assert ctx.accepts_key("ocean_age_tracer/global")

    def test_accepts_key_without_a_key_rule(self) -> None:
        """Test that a grammar with no ``key`` rule, and so no entries, accepts no name."""
        ctx = ParseContext(compile_grammar("start: integer\n%import config.integer"), {})

        assert not ctx.accepts_key("a")

    def test_normalise_key_leaves_a_case_sensitive_key_alone(self, ctx) -> None:
        """Test the format that matches keys exactly, which is all but the namelist."""
        assert ctx.normalise_key("MixedCase") == "MixedCase"

    def test_normalise_key_uppercases_a_case_insensitive_one(self) -> None:
        """Test the namelist, where two spellings of a key have to be the same entry.

        The spelling the caller used is kept only for the file text of a brand-new entry.
        """
        ctx = ParseContext(compile_grammar(WITHOUT_BLOCK), {}, key_case="upper")

        assert ctx.normalise_key("MixedCase") == "MIXEDCASE"
        assert ctx.normalise_key("MIXEDCASE") == "MIXEDCASE"

    def test_normalise_key_lowercases_when_the_parser_says_so(self) -> None:
        """Test the field table, whose reader lowercases names, as its dict does."""
        ctx = ParseContext(compile_grammar(WITHOUT_BLOCK), {}, key_case="lower")

        assert ctx.normalise_key("MixedCase") == "mixedcase"
        assert ctx.normalise_key("mixedcase") == "mixedcase"

    def test_normalise_key_refuses_a_case_it_does_not_know(self) -> None:
        """Test that a misspelt case fails, rather than leaving the keys case-sensitive."""
        ctx = ParseContext(compile_grammar(WITHOUT_BLOCK), {}, key_case="Upper")

        with pytest.raises(KeyError):
            ctx.normalise_key("a")


# A grammar with one of each shape the views have to tell apart: a plain repetition of each
# kind, a rule with a longer expansion, a rule that is a single terminal, and a choice of
# value types. Every rule hangs off ``start``, because Lark drops what it cannot reach.
INFO_GRAMMAR = """
    start: entry* only_terminal? repeated plus_repeated two_ways?
    entry: key equal value line_end
    equal: "="
    only_terminal: EQUALS
    EQUALS: "=="
    ?value: integer | float
    repeated: integer*
    plus_repeated: nested+
    nested: integer
    two_ways: integer | float | key equal
    line_end: ws* NEWLINE

    %import config.key
    %import config.integer
    %import config.float
    %import config.ws
    %import config.NEWLINE
"""


@pytest.fixture(scope="module")
def info() -> GrammarInfo:
    """Fixture returning the views over the grammar above."""
    return compile_grammar(INFO_GRAMMAR).info


def test_from_lark_groups_the_rules_and_finds_the_value_types() -> None:
    """Test that a compiled parser is turned into the two views everything else uses."""
    compiled = compile_grammar(INFO_GRAMMAR)
    info = GrammarInfo.from_lark(compiled.lark)

    assert "entry" in info.rules_by_origin
    assert all(str(rule.origin.name) == "entry" for rule in info.rules_by_origin["entry"])
    # The value types some rule uses, wherever it uses them; ``key`` is not one.
    assert info.value_rules == frozenset({"integer", "float"})


def test_compared_by_identity() -> None:
    """Test that two views over the same grammar are distinct keys.

    Memoising per grammar keys on the instance, or two grammars would share a cache entry.
    """
    compiled = compile_grammar(INFO_GRAMMAR)
    first, second = GrammarInfo.from_lark(compiled.lark), GrammarInfo.from_lark(compiled.lark)

    assert first != second
    assert len({first, second}) == 2


class TestIsRepetitionRule:
    """Which rules accept the combined children of two adjacent nodes."""

    @pytest.mark.parametrize("name", ["repeated", "plus_repeated"])
    def test_a_plain_repetition(self, info, name) -> None:
        """Test both forms, which Lark compiles to a ``_star_``/``_plus_`` helper."""
        assert info.is_repetition_rule(name)

    def test_a_rule_with_a_longer_expansion(self, info) -> None:
        """Test that a rule of several symbols cannot absorb another node's children."""
        assert not info.is_repetition_rule("entry")

    def test_a_rule_whose_alternative_is_a_single_terminal(self, info) -> None:
        """Test the branch rejecting a one-symbol expansion that is a terminal."""
        assert not info.is_repetition_rule("only_terminal")

    def test_a_rule_with_a_mixture_of_alternatives(self, info) -> None:
        """Test that one non-repetition alternative disqualifies the whole rule."""
        assert not info.is_repetition_rule("two_ways")

    def test_a_name_that_is_not_a_rule(self, info) -> None:
        """Test the lookup miss, which is how a caller may ask about any node it holds."""
        assert not info.is_repetition_rule("not_a_rule")


class TestValueRules:
    """The value types a grammar has, which is what a new value may be written as."""

    def test_the_value_types_every_rule_mentions(self, info) -> None:
        """Test that a value type counts wherever it appears in an expansion.

        ``integer`` counts in a choice, a repetition and alone; ``key`` is no value type.
        """
        assert info.value_rules == frozenset({"integer", "float"})

    def test_a_grammar_with_no_value_type_has_none(self) -> None:
        """Test that nothing is invented for a grammar that holds no value."""
        keys_only = compile_grammar("""
            start: key*

            %import config.key
            %import common.WS
            %ignore WS
        """).info

        assert keys_only.value_rules == frozenset()


class TestBlocksRunOn:
    """Whether a block has nothing to close it, so that it runs on to what follows it."""

    def test_a_block_closed_by_a_literal(self) -> None:
        """Test that a literal after the block closes it, though the tree drops it."""
        assert not compile_grammar(WITH_BLOCK).info.blocks_run_on

    def test_a_block_ending_its_entry(self) -> None:
        """Test a block that is the last thing its entry holds, as a Rose section is."""
        run_on = compile_grammar("""
            start: entry*
            entry: "[" key "]" block -> key_block
            block: inner*
            inner: key "=" integer

            %import config.key
            %import config.integer
            %import common.WS
            %ignore WS
        """).info

        assert run_on.blocks_run_on

    def test_a_rule_named_for_its_category(self) -> None:
        """Test a ``key_block`` rule that is not aliased, as MOM6 names its block rule."""
        run_on = compile_grammar("""
            start: key_block*
            key_block: key ":" block
            block: inner*
            inner: key "=" integer

            %import config.key
            %import config.integer
            %import common.WS
            %ignore WS
        """).info

        assert run_on.blocks_run_on

    def test_a_grammar_without_blocks(self) -> None:
        """Test that a format with no block has none to run on."""
        assert not compile_grammar(WITHOUT_BLOCK).info.blocks_run_on
