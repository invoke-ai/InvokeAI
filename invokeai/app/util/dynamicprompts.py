from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from dynamicprompts.commands import SequenceCommand, WildcardCommand
from dynamicprompts.generators import CombinatorialPromptGenerator, RandomPromptGenerator
from dynamicprompts.parser.parse import parse
from dynamicprompts.wildcards import WildcardManager
from dynamicprompts.wildcards.values import WildcardValues
from pyparsing import ParseException


class _MissingWildcard(Exception):
    """Raised when the combinatorial sampler reaches an unresolvable wildcard."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


class _StrictWildcardManager:
    """Wraps a `WildcardManager` and raises `_MissingWildcard` when a wildcard has no values.

    An unresolvable wildcard breaks `CombinatorialPromptGenerator` two ways: inside a variant it
    loops forever on the not-found fallback, and outside a variant it silently collapses the prompt
    to `max_prompts` copies of one result. Failing immediately in `get_values` stops both before
    any fallback text can leak, while leaving unreached alternatives and unused variable defaults
    untouched.
    """

    def __init__(self, inner: WildcardManager) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def get_values(self, wildcard: str) -> WildcardValues:
        values = self._inner.get_values(wildcard)
        if not values:
            raise _MissingWildcard(wildcard)
        return values


@dataclass(frozen=True)
class ExpandedPrompts:
    """The outcome of expanding one prompt.

    `error` is a soft failure: `prompts` always holds something submittable (the original prompt
    when expansion could not proceed), so an HTTP caller can surface the message while a caller that
    must fail hard can raise on it.
    """

    prompts: list[str]
    error: str | None = None


def expand_dynamic_prompt(
    prompt: str,
    *,
    max_prompts: int,
    combinatorial: bool,
    seed: int | None = None,
    wildcard_manager: WildcardManager | None = None,
) -> ExpandedPrompts:
    """Expand `prompt` with adieyal/dynamicprompts, guarding the cases that misbehave.

    Shared by the `/utilities/dynamicprompts` route and `DynamicPromptInvocation` so the two agree
    on guard, generator selection and error text.
    """
    try:
        if combinatorial:
            strict_manager = _StrictWildcardManager(wildcard_manager or WildcardManager())
            # A wildcard that is a direct token of the top-level sequence appears in every output, so
            # check it before generating. Otherwise a construct that loops before the sampler reaches
            # it (for example a cyclical variant with no combination) can hang instead of reporting it.
            tree = parse(prompt)
            for token in tree.tokens if isinstance(tree, SequenceCommand) else [tree]:
                if isinstance(token, WildcardCommand) and isinstance(token.wildcard, str):
                    strict_manager.get_values(token.wildcard)
            prompts = CombinatorialPromptGenerator(cast(WildcardManager, strict_manager)).generate(
                prompt, max_prompts=max_prompts
            )
        else:
            prompts = RandomPromptGenerator(wildcard_manager, seed=seed).generate(prompt, num_images=max_prompts)
    except _MissingWildcard as e:
        return ExpandedPrompts(
            prompts=[prompt],
            error=f"No values found for wildcard(s): {e.name}",
        )
    except ParseException as e:
        return ExpandedPrompts(prompts=[prompt], error=str(e))

    return ExpandedPrompts(prompts=list(prompts) if prompts else [""])
