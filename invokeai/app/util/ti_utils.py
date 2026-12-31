import re
from contextlib import ExitStack, contextmanager
from typing import Iterator, List

import invokeai.backend.util.logging as logger
from invokeai.app.services.model_records import UnknownModelException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.textual_inversion import TextualInversionModelRaw


def extract_ti_triggers_from_prompt(prompt: str) -> List[str]:
    ti_triggers: List[str] = []
    for trigger in re.findall(r"<[a-zA-Z0-9., _-]+>", prompt):
        ti_triggers.append(str(trigger))
    return ti_triggers


@contextmanager
def load_textual_inversions(
    prompt: str, base: BaseModelType, context: InvocationContext
) -> Iterator[list[tuple[str, TextualInversionModelRaw]]]:
    """Keep each prompt embedding in the RAM cache through patching and conditioning."""
    with ExitStack() as pins:
        ti_list = []
        for trigger in extract_ti_triggers_from_prompt(prompt):
            name_or_key = trigger[1:-1]
            try:
                loaded_model = context.models.load(name_or_key)
            except UnknownModelException:
                try:
                    loaded_model = context.models.load_by_attrs(
                        name=name_or_key, base=base, type=ModelType.TextualInversion
                    )
                except UnknownModelException:
                    continue
            except ValueError:
                logger.warning(f'trigger: "{trigger}" more than one similarly-named textual inversion models')
                continue
            except Exception:
                logger.warning(f'Failed to load TI model for trigger: "{trigger}"')
                continue

            if (
                loaded_model.config is None
                or loaded_model.config.base != base
                or not isinstance(loaded_model.model, TextualInversionModelRaw)
            ):
                logger.warning(f'trigger: "{trigger}" not a valid textual inversion model for this graph')
                continue
            model = pins.enter_context(loaded_model.model_in_ram())
            ti_list.append((name_or_key, model))
        try:
            yield ti_list
        finally:
            ti_list.clear()
