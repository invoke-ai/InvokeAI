from invokeai.app.invocations.baseinvocation import BaseInvocation, BaseInvocationOutput, invocation, invocation_output
from invokeai.app.invocations.fields import InputField, OutputField, StylePresetField, UIComponent
from invokeai.app.services.shared.invocation_context import InvocationContext

PROMPT_PLACEHOLDER = "{prompt}"


def apply_prompt_template(template: str, prompt: str) -> str:
    """Applies a template the way Generate does: the first {prompt} is replaced, and a template without one follows
    the prompt."""
    if PROMPT_PLACEHOLDER in template:
        return template.replace(PROMPT_PLACEHOLDER, prompt, 1)
    return " ".join(part for part in (prompt, template) if part)


@invocation_output("prompt_template_output")
class PromptTemplateOutput(BaseInvocationOutput):
    """Output for the Prompt Template node"""

    positive_prompt: str = OutputField(description="The positive prompt with the template applied")
    negative_prompt: str = OutputField(description="The negative prompt with the template applied")


@invocation(
    "prompt_template",
    title="Prompt Template",
    tags=["prompt", "template", "style", "preset"],
    category="prompt",
    version="1.0.1",
)
class PromptTemplateInvocation(BaseInvocation):
    """Applies a Style Preset template to positive and negative prompts.

    Select a Style Preset and provide positive/negative prompts. As in Generate, the first
    {prompt} placeholder in the template is replaced with your input prompt, and a template
    without one is added after your prompt.
    """

    style_preset: StylePresetField = InputField(
        description="The Style Preset to use as a template",
    )
    positive_prompt: str = InputField(
        default="",
        description="The positive prompt to insert at the template's {prompt} placeholder, or before a template without one",
        ui_component=UIComponent.Textarea,
    )
    negative_prompt: str = InputField(
        default="",
        description="The negative prompt to insert at the template's {prompt} placeholder, or before a template without one",
        ui_component=UIComponent.Textarea,
    )

    def invoke(self, context: InvocationContext) -> PromptTemplateOutput:
        # Fetch the style preset from the database
        style_preset = context._services.style_preset_records.get(self.style_preset.style_preset_id)

        # Get the template prompts
        positive_template = style_preset.preset_data.positive_prompt
        negative_template = style_preset.preset_data.negative_prompt

        rendered_positive = apply_prompt_template(positive_template, self.positive_prompt)
        rendered_negative = apply_prompt_template(negative_template, self.negative_prompt)

        return PromptTemplateOutput(
            positive_prompt=rendered_positive,
            negative_prompt=rendered_negative,
        )
