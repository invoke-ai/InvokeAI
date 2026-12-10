import traceback
from typing import Any

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import InputField, UIType
from invokeai.app.invocations.workflow_return import WorkflowReturnOutput
from invokeai.app.services.shared.execution_effects import ExecutionRef
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowCategory, WorkflowNotFoundError

CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX = "saved_workflow_input::"


def is_call_saved_workflow_dynamic_input(field_name: str) -> bool:
    return field_name.startswith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX)


def parse_call_saved_workflow_dynamic_input(field_name: str) -> tuple[str, str]:
    if not is_call_saved_workflow_dynamic_input(field_name):
        raise ValueError(f"'{field_name}' is not a call_saved_workflow dynamic input field")

    raw_identifier = field_name.removeprefix(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX)
    node_id, separator, input_field_name = raw_identifier.rpartition("::")
    if not separator or not node_id or not input_field_name:
        raise ValueError(f"Invalid call_saved_workflow dynamic input field '{field_name}'")

    return node_id, input_field_name


@invocation(
    "call_saved_workflow",
    title="Call Saved Workflow",
    tags=["workflow", "saved", "library"],
    category="workflow",
    version="1.0.0",
    use_cache=False,
    classification=Classification.Beta,
)
class CallSavedWorkflowInvocation(BaseInvocation):
    """Displays and later executes against a selected saved workflow."""

    execution_effects_enabled = True

    workflow_id: str = InputField(
        default="",
        description="The selected saved workflow ID, managed by the workflow editor UI.",
        ui_type=UIType.SavedWorkflow,
    )
    workflow_inputs: dict[str, Any] = InputField(
        default={},
        description="Literal values for the selected workflow's exposed inputs, managed by the workflow editor UI.",
        ui_hidden=True,
    )

    @classmethod
    def accepts_dynamic_input(cls, field_name: str) -> bool:
        return is_call_saved_workflow_dynamic_input(field_name)

    def validate_selected_workflow(self, context: InvocationContext):
        if not self.workflow_id:
            raise ValueError("A saved workflow must be selected before executing call_saved_workflow.")

        try:
            workflow_record = context._services.workflow_records.get(self.workflow_id)
        except WorkflowNotFoundError as e:
            raise ValueError(f"The selected saved workflow '{self.workflow_id}' could not be found.") from e

        config = context._services.configuration
        if config.multiuser:
            queue_user_id = context._data.queue_item.user_id
            user = context._services.users.get(queue_user_id)
            is_admin = bool(user and user.is_admin)
            is_owner = workflow_record.user_id == queue_user_id
            is_default = workflow_record.workflow.meta.category is WorkflowCategory.Default
            if not (is_default or is_owner or workflow_record.is_public or is_admin):
                raise ValueError(f"The selected saved workflow '{self.workflow_id}' is not accessible to this user.")

        return workflow_record

    def invoke(self, context: InvocationContext) -> WorkflowReturnOutput:
        execution = getattr(context, "execution", None)
        lifecycle_enabled = (
            getattr(getattr(context, "execution_effects", None), "allow_lifecycle_effects", False) is True
        )
        if execution is None or not lifecycle_enabled:
            self.validate_selected_workflow(context)
            return WorkflowReturnOutput(values={})

        try:
            workflow_record = execution.authorize_workflow(self.workflow_id)
            workflow_inputs = context._data.execution_workflow_inputs
            if workflow_inputs is None:
                workflow_inputs = dict(self.workflow_inputs)
            child = execution.spawn(
                workflow_record.workflow.model_dump(mode="json"),
                dict(workflow_inputs),
            )
            execution.await_dependency(
                ExecutionRef(
                    execution_node_id=child.child_execution_id,
                    state_id=context._data.execution_state_id,
                    frame_path=context._data.execution_frame,
                    frame_id=context._data.execution_frame_id,
                    workflow_call_depth=context._data.execution_workflow_call_depth,
                )
            )
        except Exception as e:
            execution.fail(
                str(e),
                error_type=type(e).__name__,
                error_traceback=traceback.format_exc(),
            )
            return WorkflowReturnOutput(values={})

        return WorkflowReturnOutput(values={})
