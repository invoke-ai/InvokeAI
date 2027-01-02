from __future__ import annotations

import pytest
from dynamicprompts.generators import CombinatorialPromptGenerator
from dynamicprompts.wildcards import WildcardManager

from invokeai.app.util.dynamicprompts import ExpandedPrompts, expand_dynamic_prompt


@pytest.fixture
def wildcard_manager() -> WildcardManager:
    return WildcardManager(root_map={"": [{"colors": ["red", "green", "blue"]}]})


@pytest.mark.timeout(5)
def test_combinatorial_rejects_unknown_wildcard_in_variant() -> None:
    # `__random__` inside a variant is parsed as a wildcard reference. Left unchecked it sends the
    # combinatorial generator into an infinite loop, so it must fail cleanly instead.
    prompt = "{__random__8chan|fenster|stuff}"
    result = expand_dynamic_prompt(prompt, max_prompts=10, combinatorial=True)

    assert result == ExpandedPrompts(prompts=[prompt], error="No values found for wildcard(s): random")


@pytest.mark.timeout(5)
def test_combinatorial_rejects_unknown_wildcard_nested_in_sequence_in_variant() -> None:
    prompt = "{a __nope__|b}"
    result = expand_dynamic_prompt(prompt, max_prompts=10, combinatorial=True)

    assert result == ExpandedPrompts(prompts=[prompt], error="No values found for wildcard(s): nope")


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    ("prompt", "missing"),
    [
        ("a __nope__ b", "nope"),
        ("__nope__", "nope"),
        ("a photo, __my_style__", "my_style"),
    ],
)
def test_combinatorial_rejects_unknown_wildcards_outside_variants(prompt: str, missing: str) -> None:
    # Regression: unresolvable wildcards outside variants do not hang, but they silently collapse
    # the prompt (see below), so they must error too.
    result = expand_dynamic_prompt(prompt, max_prompts=6, combinatorial=True)

    assert result == ExpandedPrompts(prompts=[prompt], error=f"No values found for wildcard(s): {missing}")


def test_unresolvable_wildcard_outside_a_variant_silently_collapses_the_raw_generator() -> None:
    # The upstream behaviour that makes the guard above necessary: rather than erroring, the raw
    # generator emits `max_prompts` copies of one prompt and drops the other variant's values.
    prompt = "a {red|green} __nope__ ball"
    generated = CombinatorialPromptGenerator().generate(prompt, max_prompts=6)

    assert len(generated) == 6
    assert len(set(generated)) == 1
    result = expand_dynamic_prompt(prompt, max_prompts=6, combinatorial=True)
    assert result == ExpandedPrompts(prompts=[prompt], error="No values found for wildcard(s): nope")


@pytest.mark.parametrize("prompt", ["plain text", "{a|b|c}", "a {2$$x|y|z}"])
def test_combinatorial_allows_prompts_without_wildcards(prompt: str) -> None:
    result = expand_dynamic_prompt(prompt, max_prompts=10, combinatorial=True)

    assert result.error is None


def test_combinatorial_resolves_known_wildcards_and_rejects_unknown_ones(
    wildcard_manager: WildcardManager,
) -> None:
    assert (
        expand_dynamic_prompt(
            "a __colors__ ball", max_prompts=10, combinatorial=True, wildcard_manager=wildcard_manager
        ).error
        is None
    )
    assert (
        expand_dynamic_prompt(
            "{__colors__|x}", max_prompts=10, combinatorial=True, wildcard_manager=wildcard_manager
        ).error
        is None
    )

    result = expand_dynamic_prompt(
        "a {__colors__|__nope__} ball",
        max_prompts=10,
        combinatorial=True,
        wildcard_manager=wildcard_manager,
    )
    assert result == ExpandedPrompts(
        prompts=["a {__colors__|__nope__} ball"],
        error="No values found for wildcard(s): nope",
    )


@pytest.mark.timeout(20)
def test_resolvable_wildcard_in_a_variant_generates_instead_of_hanging(
    wildcard_manager: WildcardManager,
) -> None:
    result = expand_dynamic_prompt(
        "{__colors__|x}", max_prompts=5, combinatorial=True, wildcard_manager=wildcard_manager
    )

    assert result.error is None
    assert sorted(result.prompts) == ["blue", "green", "red", "x"]


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "prompt",
    [
        "${c={__nope__|x}} a ${c}",
        "${c=__nope__} a ${c}",
        "a ${c:{__nope__|x}}",
        "${w=nope} __${w}__",
    ],
)
def test_combinatorial_rejects_unknown_wildcards_in_variables(prompt: str) -> None:
    result = expand_dynamic_prompt(prompt, max_prompts=10, combinatorial=True)

    assert result == ExpandedPrompts(prompts=[prompt], error="No values found for wildcard(s): nope")


def test_combinatorial_allows_resolvable_wildcards_in_variables(
    wildcard_manager: WildcardManager,
) -> None:
    assert (
        expand_dynamic_prompt(
            "${c={__colors__|x}} a ${c}", max_prompts=10, combinatorial=True, wildcard_manager=wildcard_manager
        ).error
        is None
    )
    assert (
        expand_dynamic_prompt(
            "a ${c:__colors__}", max_prompts=10, combinatorial=True, wildcard_manager=wildcard_manager
        ).error
        is None
    )


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        # `c` is set, so the default never runs.
        ("${c=red} a ${c:{__nope__|x}}", [" a red"]),
        # The lazy value is never read.
        ("${c={__nope__|x}} a", [" a"]),
        # The lazy value is replaced before `c` is read.
        ("${c={__nope__|x}} ${c=red} a ${c}", ["  a red"]),
        # An immediate value is sampled once, keeping only its first result.
        ("${c=!{red|__nope__}} a ${c}", [" a red"]),
        # Allowing zero options makes the first result an empty string.
        ("${c=!{0-1$$__nope__|{__nope__}}} a ${c}", [" a "]),
        # Picking several options keeps the first combination when earlier options suffice.
        ("${c=!{2$$red|blue|__nope__}} a ${c}", [" a red,blue"]),
        ("${c=!{2-3$$red|blue|{__nope__}}} a ${c}", [" a red,blue"]),
        # The same when the first option is itself a variant.
        ("${c=!{2$$${red|green}|blue|__nope__}} a ${c}".replace("${red|green}", "{red|green}"), [" a red,blue"]),
        # Cyclical multi-pick with enough distinct options.
        ("${c=!{@2$$red|blue}} a ${c}", [" a red,blue"]),
    ],
)
def test_combinatorial_ignores_unreached_unknown_wildcards_in_variables(prompt: str, expected: list[str]) -> None:
    result = expand_dynamic_prompt(prompt, max_prompts=10, combinatorial=True)

    assert result == ExpandedPrompts(prompts=expected)


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "prompt",
    [
        # Unknown wildcard actually reached inside an immediate value must not leak fallback text.
        "${c=!{2$$__nope__|red}} a ${c}",
        "${a=!{__nope__|__nope2__}} ${a}",
        "${c=!${d:{__nope__|q}}} ${c}",
        "${c=!{2$$red|red|__nope__|{__nope__}}} a ${c}",
        "${c=!{__nope__|x}} a {b|d}",
        "${c=!__nope__ {a|b}} a ${c}",
        # Immediate values that would hang or yield no result when reaching an unknown wildcard.
        "${c=!{2$$__nope__|{__nope__}|red}} a ${c}",
        "${c=!{__nope__}} a ${c}",
        "${c=!{{2$$__nope__|{__nope__}}|red}} a ${c}",
        "${c=!x ${d:{__nope__}}} a ${c}",
        "${c=!{__nope__}} ${c=red} a ${c}",
        "${c=!{2$$red|red|{__nope__}}} a ${c}",
        "${c=!{@2$$__nope__}} a",
        "${c=!{@2$$red|blue}} a ${c} __nope__",
    ],
)
def test_combinatorial_rejects_unknown_wildcards_reached_in_immediate_values(prompt: str) -> None:
    result = expand_dynamic_prompt(prompt, max_prompts=10, combinatorial=True)

    assert result == ExpandedPrompts(prompts=[prompt], error="No values found for wildcard(s): nope")


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "prompt",
    [
        # A cyclical variant repeats "red" forever and the two-pick dedupes every repeat away, so the
        # immediate value never produces a result and the sampler never reaches "__nope__".
        "${c=!{2$$${x:{@red}}|red}} __nope__",
        # A cyclical multi-pick with fewer distinct options than picks has no combination to cycle over.
        "${c=!{@2$$red|red}} __nope__",
        "{@2$$red|red} __nope__",
        # These reached the client as a 500 (StopIteration / KeyError) instead of the missing-wildcard message.
        "{2$$red|red} __nope__",
        "${x} __nope__",
    ],
)
def test_combinatorial_reports_top_level_unknown_wildcard_without_hanging(prompt: str) -> None:
    result = expand_dynamic_prompt(prompt, max_prompts=1, combinatorial=True)

    assert result == ExpandedPrompts(prompts=[prompt], error="No values found for wildcard(s): nope")


def test_random_generator_leaves_unknown_wildcards_as_literal_text() -> None:
    result = expand_dynamic_prompt("a __nope__ ball", max_prompts=2, combinatorial=False, seed=0)

    assert result == ExpandedPrompts(prompts=["a __nope__ ball", "a __nope__ ball"])
