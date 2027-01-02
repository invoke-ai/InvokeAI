import copy
import itertools
import sys
import weakref
from contextvars import ContextVar
from functools import wraps
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Concatenate,
    Iterable,
    Literal,
    Optional,
    ParamSpec,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel, GetCoreSchemaHandler, GetJsonSchemaHandler, PrivateAttr, ValidationError
from pydantic.fields import Field
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema

from invokeai.app.invocations import load_all_modules
from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    InvocationRegistry,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.call_saved_workflow import (
    CallSavedWorkflowInvocation,
    is_call_saved_workflow_dynamic_input,
)
from invokeai.app.invocations.collections import (
    CollectionCartesianInvocation,
    CollectionConcatInvocation,
    CollectionZipInvocation,
)
from invokeai.app.invocations.fields import Input, InputField, OutputField, OutputScope, UIType
from invokeai.app.invocations.logic import BRANCH_LINKAGE_FIELD, BranchInvocation, BranchReturnInvocation, IfInvocation
from invokeai.app.invocations.loops import (
    LOOP_LINKAGE_FIELD,
    ForInvocation,
    ForReturnInvocation,
)
from invokeai.app.invocations.workflow_return import WorkflowReturnInvocation
from invokeai.app.services.shared.graph_models import BranchSpec, Edge, EdgeConnection
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.util.misc import uuid_string

load_all_modules()

if TYPE_CHECKING:
    import networkx as nx

    from invokeai.app.services.shared.graph_loop_topology import LoopTopology
else:
    _FACADE_MODULE_NAME = "invokeai.app.services.shared.graph"

    class _LazyNetworkX:
        _module: Any | None = None

        def _load(self) -> Any:
            if self._module is None:
                import networkx

                self._module = networkx
            return self._module

        def __getattr__(self, name: str) -> Any:
            facade = sys.modules.get(_FACADE_MODULE_NAME)
            if facade is not None:
                facade_nx = vars(facade).get("nx")
                if facade_nx is not None and facade_nx is not self:
                    return getattr(facade_nx, name)
            return getattr(self._load(), name)

    nx = _LazyNetworkX()


NoneType = type(None)
_ConditionalInputs = IfInvocation | BranchReturnInvocation
_ConditionalValue = IfInvocation | BranchInvocation
_CollectorInputTypesCache = dict[str, set[Any]]

_ACTIVE_FACADE_OVERRIDES: ContextVar[frozenset[str]] = ContextVar("active_facade_overrides", default=frozenset())

# Port name constants
ITEM_FIELD = "item"
COLLECTION_FIELD = "collection"
_RESERVED_EFFECT_PORTS = frozenset({"type", "output_meta", LOOP_LINKAGE_FIELD, BRANCH_LINKAGE_FIELD})


def _get_facade_override(name: str, implementation: Callable[..., Any]) -> Callable[..., Any]:
    """Preserve graph.py monkeypatch seams after moving implementations here."""

    facade = sys.modules.get("invokeai.app.services.shared.graph")
    if facade is None:
        return implementation
    override = vars(facade).get(name)
    if override is None or override is implementation:
        return implementation

    # A compatibility wrapper commonly saves the facade function and calls it from the override. In that case the
    # saved function must execute its canonical body instead of rediscovering the wrapper. The extra frame check keeps
    # the wrapper's side effects single-shot; the context guard covers callable overrides without a Python code object.
    caller = sys._getframe(1)
    override_code = getattr(override, "__code__", None)
    if caller.f_back is not None and override_code is not None and caller.f_back.f_code is override_code:
        return implementation
    if name in _ACTIVE_FACADE_OVERRIDES.get():
        return implementation

    @wraps(override)
    def dispatch(*args: Any, **kwargs: Any) -> Any:
        token = _ACTIVE_FACADE_OVERRIDES.set(_ACTIVE_FACADE_OVERRIDES.get() | {name})
        try:
            return override(*args, **kwargs)
        finally:
            _ACTIVE_FACADE_OVERRIDES.reset(token)

    return dispatch


def get_output_field_type(node: BaseInvocation, field: str) -> Any:
    implementation = _get_facade_override("get_output_field_type", get_output_field_type)
    if implementation is not get_output_field_type:
        return implementation(node, field)

    # TODO(psyche): This is awkward - if field_info is None, it means the field is not defined in the output, which
    # really should raise. The consumers of this utility expect it to never raise, and return None instead. Fixing this
    # would require some fairly significant changes and I don't want risk breaking anything.
    try:
        invocation_class = type(node)
        invocation_output_class = invocation_class.get_output_annotation()
        field_info = invocation_output_class.model_fields.get(field)
        assert field_info is not None, f"Output field '{field}' not found in {invocation_output_class.get_type()}"
        output_field_type = field_info.annotation
        return output_field_type
    except Exception:
        return None


def get_output_field_scope(node: BaseInvocation, field: str) -> OutputScope | None:
    implementation = _get_facade_override("get_output_field_scope", get_output_field_scope)
    if implementation is not get_output_field_scope:
        return implementation(node, field)

    try:
        invocation_class = type(node)
        invocation_output_class = invocation_class.get_output_annotation()
        field_info = invocation_output_class.model_fields.get(field)
        assert field_info is not None, f"Output field '{field}' not found in {invocation_output_class.get_type()}"
        json_schema_extra = field_info.json_schema_extra
        if not isinstance(json_schema_extra, dict):
            return None
        output_scope = json_schema_extra.get("output_scope")
        if output_scope is None:
            return None
        return OutputScope(output_scope)
    except Exception:
        return None


def get_input_field_type(node: BaseInvocation, field: str) -> Any:
    implementation = _get_facade_override("get_input_field_type", get_input_field_type)
    if implementation is not get_input_field_type:
        return implementation(node, field)

    # TODO(psyche): This is awkward - if field_info is None, it means the field is not defined in the output, which
    # really should raise. The consumers of this utility expect it to never raise, and return None instead. Fixing this
    # would require some fairly significant changes and I don't want risk breaking anything.
    try:
        invocation_class = type(node)
        field_info = invocation_class.model_fields.get(field)
        assert field_info is not None, f"Input field '{field}' not found in {invocation_class.get_type()}"
        input_field_type = field_info.annotation
        return input_field_type
    except Exception:
        return None


def is_union_subtype(t1, t2):
    implementation = _get_facade_override("is_union_subtype", is_union_subtype)
    if implementation is not is_union_subtype:
        return implementation(t1, t2)

    t1_args = get_args(t1)
    t2_args = get_args(t2)
    if not t1_args:
        # t1 is a single type
        return t1 in t2_args
    else:
        # t1 is a Union, check that all of its types are in t2_args
        return all(arg in t2_args for arg in t1_args)


def is_list_or_contains_list(t):
    implementation = _get_facade_override("is_list_or_contains_list", is_list_or_contains_list)
    if implementation is not is_list_or_contains_list:
        return implementation(t)

    t_args = get_args(t)

    # If the type is a List
    if get_origin(t) is list:
        return True

    # If the type is a Union
    elif t_args:
        # Check if any of the types in the Union is a List
        for arg in t_args:
            if get_origin(arg) is list:
                return True
    return False


def is_any(t: Any) -> bool:
    implementation = _get_facade_override("is_any", is_any)
    if implementation is not is_any:
        return implementation(t)

    return t == Any or Any in get_args(t)


def extract_collection_item_types(t: Any) -> set[Any]:
    implementation = _get_facade_override("extract_collection_item_types", extract_collection_item_types)
    if implementation is not extract_collection_item_types:
        return implementation(t)

    """Extracts list item types from a collection annotation, including unions containing list branches."""
    if is_any(t):
        return {Any}

    if get_origin(t) is list:
        return {arg for arg in get_args(t) if arg != NoneType}

    item_types: set[Any] = set()
    for arg in get_args(t):
        if is_any(arg):
            item_types.add(Any)
        elif get_origin(arg) is list:
            item_types.update(item_arg for item_arg in get_args(arg) if item_arg != NoneType)
    return item_types


def _is_subtype(sub: Any, sup: Any) -> bool:
    """Whether every value of type form `sub` is a value of `sup`, for any form collector types resolve to.

    issubclass() raises TypeError for a union first argument and a parameterized-generic second argument; an
    escaped TypeError turns graph validation into a 500 instead of a validation error.
    """
    if sub == sup:
        return True
    sub_origin = get_origin(sub)
    if sub_origin in (Union, UnionType):
        return all(_is_subtype(arg, sup) for arg in get_args(sub))
    if sub_origin is Literal and len(get_args(sub)) > 1:
        # A Literal is the union of its values; check each, so `Literal["a", 1]` fits `str | int`.
        return all(_is_subtype(Literal[value], sup) for value in get_args(sub))
    if get_origin(sup) in (Union, UnionType):
        return any(_is_subtype(sub, arg) for arg in get_args(sup))
    if sub_origin is Literal:
        (value,) = get_args(sub)
        if get_origin(sup) is Literal:
            # Compare by equality, as pydantic does: it accepts `True` for `Literal[1]`.
            return value in get_args(sup)
        # As `_resolve_item_input_types` does, a value is of its own type: `Literal[True]` fits `int`.
        return _is_subtype(type(value), sup)
    try:
        return issubclass(sub, sup)
    except TypeError:
        # Parameterized generics and other non-class forms match only themselves.
        return False


def _accepts_none_at_depth(annotation: Any, depth: int) -> bool:
    if annotation is Any:
        return True
    if not depth:
        return _is_subtype(NoneType, annotation)
    origin = get_origin(annotation)
    if origin is list:
        return any(_accepts_none_at_depth(item, depth - 1) for item in get_args(annotation))
    return origin in (Union, UnionType) and any(_accepts_none_at_depth(arg, depth) for arg in get_args(annotation))


def _accepts_unwired_result(node: BaseInvocation, field: str, depth: int) -> bool:
    if isinstance(node, CallSavedWorkflowInvocation) and is_call_saved_workflow_dynamic_input(field):
        return True
    if not _accepts_none_at_depth(get_input_field_type(node, field), depth):
        return False
    if depth:
        return True
    # BaseInvocation checks required inputs separately, even for Any or nullable annotations.
    extra = type(node).model_fields[field].json_schema_extra
    return not (isinstance(extra, dict) and extra.get("orig_required"))


def are_connection_types_compatible(from_type: Any, to_type: Any) -> bool:
    implementation = _get_facade_override("are_connection_types_compatible", are_connection_types_compatible)
    if implementation is not are_connection_types_compatible:
        return implementation(from_type, to_type)

    if not from_type or not to_type:
        return False

    # Ports are compatible
    if from_type == to_type or is_any(from_type) or is_any(to_type):
        return True

    if from_type in get_args(to_type):
        return True

    if to_type in get_args(from_type):
        return True

    # allow int -> float, pydantic will cast for us
    if from_type is int and to_type is float:
        return True

    # allow int|float -> str, pydantic will cast for us
    if (from_type is int or from_type is float) and to_type is str:
        return True

    # Prefer issubclass when both are real classes
    try:
        if isinstance(from_type, type) and isinstance(to_type, type):
            return issubclass(from_type, to_type)
    except TypeError:
        pass

    # Union-to-Union (or Union-to-non-Union) handling
    return is_union_subtype(from_type, to_type)


def are_connections_compatible(
    from_node: BaseInvocation, from_field: str, to_node: BaseInvocation, to_field: str
) -> bool:
    """Determines if a connection between fields of two nodes is compatible."""

    implementation = _get_facade_override("are_connections_compatible", are_connections_compatible)
    if implementation is not are_connections_compatible:
        return implementation(from_node, from_field, to_node, to_field)

    # TODO: handle iterators and collectors
    from_type = get_output_field_type(from_node, from_field)
    to_type = get_input_field_type(to_node, to_field)

    return are_connection_types_compatible(from_type, to_type)


T = TypeVar("T")


def copydeep(obj: T) -> T:
    """Deep-copies an object. If it is a pydantic model, use the model's copy method."""
    implementation = _get_facade_override("copydeep", copydeep)
    if implementation is not copydeep:
        return implementation(obj)

    if isinstance(obj, BaseModel):
        return obj.model_copy(deep=True)
    return copy.deepcopy(obj)


class NodeAlreadyInGraphError(ValueError):
    pass


class InvalidEdgeError(ValueError):
    pass


class NodeNotFoundError(ValueError):
    pass


class NodeAlreadyExecutedError(ValueError):
    pass


class DuplicateNodeIdError(ValueError):
    pass


class NodeFieldNotFoundError(ValueError):
    pass


class NodeIdMismatchError(ValueError):
    pass


class CyclicalGraphError(ValueError):
    pass


class UnknownGraphValidationError(ValueError):
    pass


class NodeInputError(ValueError):
    """Raised when a node fails preparation. This occurs when a node's inputs are being set from its incomers, but an
    input fails validation.

    Attributes:
        node: The node that failed preparation. Note: only successfully set fields will be accurate. Review the error to
            determine which field caused the failure.
    """

    def __init__(self, node: BaseInvocation, e: ValidationError):
        self.original_error = e
        self.node = node
        # When preparing a node, we set each input one-at-a-time. We may thus safely assume that the first error
        # represents the first input that failed.
        self.failed_input = loc_to_dot_sep(e.errors()[0]["loc"])
        super().__init__(f"Node {node.id} has invalid incoming input for {self.failed_input}")


def loc_to_dot_sep(loc: tuple[Union[str, int], ...]) -> str:
    """Helper to pretty-print pydantic error locations as dot-separated strings.
    Taken from https://docs.pydantic.dev/latest/errors/errors/#customize-error-messages
    """
    implementation = _get_facade_override("loc_to_dot_sep", loc_to_dot_sep)
    if implementation is not loc_to_dot_sep:
        return implementation(loc)

    path = ""
    for i, x in enumerate(loc):
        if isinstance(x, str):
            if i > 0:
                path += "."
            path += x
        else:
            path += f"[{x}]"
    return path


@invocation_output("iterate_output")
class IterateInvocationOutput(BaseInvocationOutput):
    """Used to connect iteration outputs. Will be expanded to a specific output."""

    item: Any = OutputField(
        description="The item being iterated over", title="Collection Item", ui_type=UIType._CollectionItem
    )
    index: int = OutputField(description="The index of the item", title="Index")
    total: int = OutputField(description="The total number of items", title="Total")


# TODO: Fill this out and move to invocations
@invocation("iterate", version="1.1.0", use_cache=False)
class IterateInvocation(BaseInvocation):
    """Iterates over a list of items"""

    execution_effects_enabled = True

    collection: list[Any] = InputField(
        description="The list of items to iterate over", default=[], ui_type=UIType._Collection
    )
    index: int = InputField(description="The index, will be provided on executed iterators", default=0, ui_hidden=True)

    def invoke(self, context: InvocationContext) -> IterateInvocationOutput:
        """Produces the outputs as values"""
        item = self.collection[self.index]
        execution = getattr(context, "execution", None)
        if execution is not None:
            execution.emit("item", item, sequence=self.index)
            if self.index + 1 >= len(self.collection):
                execution.close_stream("item")
        return IterateInvocationOutput(item=item, index=self.index, total=len(self.collection))

    def get_event_invocation(self) -> "IterateInvocation":
        event_invocation = self.model_copy()
        event_invocation.collection = []
        return event_invocation


@invocation_output("collect_output")
class CollectInvocationOutput(BaseInvocationOutput):
    collection: list[Any] = OutputField(
        description="The collection of input items", title="Collection", ui_type=UIType._Collection
    )


@invocation("collect", version="1.1.0", use_cache=False)
class CollectInvocation(BaseInvocation):
    """Collects values into a collection"""

    item: Optional[Any] = InputField(
        default=None,
        description="The item to collect (all inputs must be of the same type)",
        ui_type=UIType._CollectionItem,
        title="Collection Item",
        input=Input.Connection,
    )
    collection: list[Any] = InputField(
        description="An optional collection to append to",
        default=[],
        ui_type=UIType._Collection,
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> CollectInvocationOutput:
        """Invoke with provided services and return outputs."""
        return CollectInvocationOutput(collection=copy.copy(self.collection))

    def get_event_invocation(self) -> "CollectInvocation":
        event_invocation = self.model_copy()
        event_invocation.collection = []
        return event_invocation


class AnyInvocation(BaseInvocation):
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        def validate_invocation(v: Any) -> "AnyInvocation":
            return InvocationRegistry.get_invocation_typeadapter().validate_python(v)

        return core_schema.no_info_plain_validator_function(validate_invocation)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        # Nodes are too powerful, we have to make our own OpenAPI schema manually
        # No but really, because the schema is dynamic depending on loaded nodes, we need to generate it manually
        oneOf: list[dict[str, str]] = []
        names = [i.__name__ for i in InvocationRegistry.get_invocation_classes()]
        for name in sorted(names):
            oneOf.append({"$ref": f"#/components/schemas/{name}"})
        return {"oneOf": oneOf}


class AnyInvocationOutput(BaseInvocationOutput):
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: GetCoreSchemaHandler):
        def validate_invocation_output(v: Any) -> "AnyInvocationOutput":
            return InvocationRegistry.get_output_typeadapter().validate_python(v)

        return core_schema.no_info_plain_validator_function(validate_invocation_output)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        # Nodes are too powerful, we have to make our own OpenAPI schema manually
        # No but really, because the schema is dynamic depending on loaded nodes, we need to generate it manually

        oneOf: list[dict[str, str]] = []
        names = [i.__name__ for i in InvocationRegistry.get_output_classes()]
        for name in sorted(names):
            oneOf.append({"$ref": f"#/components/schemas/{name}"})
        return {"oneOf": oneOf}


_EdgeListMutationParams = ParamSpec("_EdgeListMutationParams")
_EdgeListMutationResult = TypeVar("_EdgeListMutationResult")


def _invalidates_edge_indexes(
    method: Callable[Concatenate["_EdgeList", _EdgeListMutationParams], _EdgeListMutationResult],
) -> Callable[Concatenate["_EdgeList", _EdgeListMutationParams], _EdgeListMutationResult]:
    @wraps(method)
    def wrapped(
        self: "_EdgeList", *args: _EdgeListMutationParams.args, **kwargs: _EdgeListMutationParams.kwargs
    ) -> _EdgeListMutationResult:
        try:
            return method(self, *args, **kwargs)
        finally:
            self._invalidate_indexes()

    return wrapped


class _EdgeList(list[Edge]):
    """A graph-owned edge list that invalidates adjacency indexes after direct mutation."""

    def __init__(self, edges: Iterable[Edge], owner: "Graph") -> None:
        super().__init__(edges)
        self._owner_ref = weakref.ref(owner)

    def _invalidate_indexes(self) -> None:
        owner_ref = getattr(self, "_owner_ref", None)
        owner = owner_ref() if owner_ref is not None else None
        if owner is not None:
            owner._invalidate_edge_indexes()

    def __getstate__(self) -> dict[str, Any]:
        return {}

    @_invalidates_edge_indexes
    def append(self, edge: Edge) -> None:
        super().append(edge)

    @_invalidates_edge_indexes
    def extend(self, edges: Iterable[Edge]) -> None:
        super().extend(edges)

    @_invalidates_edge_indexes
    def insert(self, index: int, edge: Edge) -> None:
        super().insert(index, edge)

    @_invalidates_edge_indexes
    def __setitem__(self, index: Any, value: Any) -> None:
        super().__setitem__(index, value)

    @_invalidates_edge_indexes
    def __delitem__(self, index: Any) -> None:
        super().__delitem__(index)

    @_invalidates_edge_indexes
    def __iadd__(self, edges: Iterable[Edge]):
        return super().__iadd__(edges)

    @_invalidates_edge_indexes
    def __imul__(self, value: int):
        return super().__imul__(value)

    @_invalidates_edge_indexes
    def clear(self) -> None:
        super().clear()

    @_invalidates_edge_indexes
    def pop(self, index: int = -1) -> Edge:
        return super().pop(index)

    @_invalidates_edge_indexes
    def remove(self, edge: Edge) -> None:
        super().remove(edge)

    @_invalidates_edge_indexes
    def reverse(self) -> None:
        super().reverse()

    @_invalidates_edge_indexes
    def sort(self, *, key=None, reverse: bool = False) -> None:
        super().sort(key=key, reverse=reverse)


class _GraphEdgeIndexes:
    """Process-local adjacency indexes kept out of pydantic's attribute lookup path."""

    __slots__ = ("input_edges_by_node", "output_edges_by_node")

    def __init__(self) -> None:
        self.input_edges_by_node: Optional[dict[str, list[Edge]]] = None
        self.output_edges_by_node: Optional[dict[str, list[Edge]]] = None


class Graph(BaseModel):
    """A validated invocation graph made of nodes and typed edges."""

    id: str = Field(description="The id of this graph", default_factory=uuid_string)
    # TODO: use a list (and never use dict in a BaseModel) because pydantic/fastapi hates me
    nodes: dict[str, AnyInvocation] = Field(description="The nodes in this graph", default_factory=dict)
    edges: list[Edge] = Field(
        description="The connections between nodes and their fields in this graph",
        default_factory=list,
    )
    branches: dict[str, BranchSpec] = Field(default_factory=dict, exclude_if=lambda value: not value)
    _edge_indexes: _GraphEdgeIndexes = PrivateAttr(default_factory=_GraphEdgeIndexes)

    def _rebind_edge_list(self) -> None:
        object.__setattr__(self, "edges", _EdgeList(self.edges, self))
        self._invalidate_edge_indexes()

    def model_post_init(self, __context: Any) -> None:
        self._rebind_edge_list()

    def model_copy(self, *, update: Optional[dict[str, Any]] = None, deep: bool = False) -> "Graph":
        copied = super().model_copy(update=update, deep=deep)
        copied.__pydantic_private__["_edge_indexes"] = _GraphEdgeIndexes()
        copied._rebind_edge_list()
        return copied

    def __copy__(self) -> "Graph":
        copied = super().__copy__()
        copied.__pydantic_private__["_edge_indexes"] = _GraphEdgeIndexes()
        copied._rebind_edge_list()
        return copied

    def __deepcopy__(self, memo: Optional[dict[int, Any]] = None) -> "Graph":
        copied = super().__deepcopy__(memo)
        copied.__pydantic_private__["_edge_indexes"] = _GraphEdgeIndexes()
        copied._rebind_edge_list()
        return copied

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._rebind_edge_list()

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "edges":
            value = _EdgeList(value, self)
            super().__setattr__(name, value)
            self._invalidate_edge_indexes()
            return
        super().__setattr__(name, value)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Graph):
            return NotImplemented
        return (
            self.id == other.id
            and self.nodes == other.nodes
            and self.edges == other.edges
            and self.branches == other.branches
        )

    def _invalidate_edge_indexes(self) -> None:
        indexes = self.__pydantic_private__["_edge_indexes"]
        indexes.input_edges_by_node = None
        indexes.output_edges_by_node = None

    def _ensure_edge_indexes(self) -> None:
        indexes = self.__pydantic_private__["_edge_indexes"]
        if indexes.input_edges_by_node is not None and indexes.output_edges_by_node is not None:
            return

        input_edges_by_node: dict[str, list[Edge]] = {}
        output_edges_by_node: dict[str, list[Edge]] = {}
        for edge in self.edges:
            input_edges_by_node.setdefault(edge.destination.node_id, []).append(edge)
            output_edges_by_node.setdefault(edge.source.node_id, []).append(edge)
        indexes.input_edges_by_node = input_edges_by_node
        indexes.output_edges_by_node = output_edges_by_node

    def _add_edge_to_indexes(self, edge: Edge) -> None:
        indexes = self.__pydantic_private__["_edge_indexes"]
        if indexes.input_edges_by_node is not None:
            indexes.input_edges_by_node.setdefault(edge.destination.node_id, []).append(edge)
        if indexes.output_edges_by_node is not None:
            indexes.output_edges_by_node.setdefault(edge.source.node_id, []).append(edge)

    def _remove_edge_from_indexes(self, edge: Edge) -> None:
        indexes = self.__pydantic_private__["_edge_indexes"]
        if indexes.input_edges_by_node is not None:
            input_edges = indexes.input_edges_by_node.get(edge.destination.node_id)
            if input_edges is not None:
                input_edges.remove(edge)
        if indexes.output_edges_by_node is not None:
            output_edges = indexes.output_edges_by_node.get(edge.source.node_id)
            if output_edges is not None:
                output_edges.remove(edge)

    def add_node(self, node: BaseInvocation) -> None:
        """Adds a node to a graph

        :raises NodeAlreadyInGraphError: the node is already present in the graph.
        """

        if node.id in self.nodes:
            raise NodeAlreadyInGraphError()

        self.nodes[node.id] = node

    def delete_node(self, node_id: str) -> None:
        """Deletes a node from a graph"""

        try:
            # Delete edges for this node
            input_edges = self._get_input_edges(node_id, include_loop_linkage=True)
            output_edges = self._get_output_edges(node_id, include_loop_linkage=True)

            for edge in input_edges:
                self.delete_edge(edge)

            for edge in output_edges:
                self.delete_edge(edge)

            del self.nodes[node_id]

        except NodeNotFoundError:
            pass  # Ignore, not doesn't exist (should this throw?)

    def add_edge(self, edge: Edge) -> None:
        """Adds an edge to a graph

        :raises InvalidEdgeError: the provided edge is invalid.
        """

        self._add_edge(edge, allow_inputless_source_collector=False)

    def _add_edge(self, edge: Edge, allow_inputless_source_collector: bool) -> None:
        destination_node = self._validate_edge(edge, allow_inputless_source_collector)
        if edge not in self.edges:
            list.append(self.edges, edge)
            self._add_edge_to_indexes(edge)
            try:
                self._validate_type_dependents_after_edge(edge, destination_node)
            except Exception:
                self.delete_edge(edge)
                raise
        else:
            raise InvalidEdgeError()

    def _get_upstream_collector_ids(
        self, node: BaseInvocation, collector_input_types_cache: _CollectorInputTypesCache
    ) -> list[str]:
        """Find collectors whose inferred item types contribute to this node's input types."""
        if isinstance(node, CollectInvocation):
            input_edges = [
                *self._get_input_edges(node.id, ITEM_FIELD),
                *self._get_input_edges(node.id, COLLECTION_FIELD),
            ]
        elif isinstance(node, IterateInvocation):
            input_edges = self._get_input_edges(node.id, COLLECTION_FIELD)
        elif isinstance(node, _ConditionalInputs):
            input_edges = [
                *self._get_input_edges(node.id, "true_input"),
                *self._get_input_edges(node.id, "false_input"),
            ]
        else:
            return []

        pending = [edge.source for edge in input_edges]
        visited_connections: set[tuple[str, str]] = set()
        visited_collectors: set[str] = set()
        upstream_collectors: list[str] = []

        while pending:
            connection = pending.pop()
            key = (connection.node_id, connection.field)
            if key in visited_connections:
                continue
            visited_connections.add(key)

            source_node = self.get_node(connection.node_id)
            if isinstance(source_node, CollectInvocation) and connection.field == COLLECTION_FIELD:
                if source_node.id in visited_collectors:
                    continue
                visited_collectors.add(source_node.id)
                source_root_type = self._get_collector_input_root_type(source_node.id, collector_input_types_cache)
                if source_root_type is None:
                    continue
                input_edges = [
                    *self._get_input_edges(source_node.id, ITEM_FIELD),
                    *self._get_input_edges(source_node.id, COLLECTION_FIELD),
                ]
                if input_edges:
                    pending.extend(edge.source for edge in input_edges)
                    upstream_collectors.append(source_node.id)
            elif isinstance(source_node, IterateInvocation) and connection.field == ITEM_FIELD:
                pending.extend(edge.source for edge in self._get_input_edges(source_node.id, COLLECTION_FIELD))
            elif isinstance(source_node, _ConditionalValue) and connection.field == "value":
                sources = self._get_effective_output_connections(source_node.id, connection.field)
                if sources is not None:
                    pending.extend(sources)

        return upstream_collectors

    def _validate_type_dependents_after_edge(self, edge: Edge, node: BaseInvocation) -> None:
        """Revalidate affected upstream collectors and downstream collector/iterator contracts after edge changes."""
        if isinstance(node, _ConditionalInputs):
            if edge.destination.field not in ("true_input", "false_input"):
                return
        elif isinstance(node, CollectInvocation):
            if edge.destination.field not in (ITEM_FIELD, COLLECTION_FIELD):
                return
        else:
            return

        collector_input_types_cache: _CollectorInputTypesCache = {}
        upstream_nodes = [
            self.get_node(node_id) for node_id in self._get_upstream_collector_ids(node, collector_input_types_cache)
        ]
        pending_nodes: list[_ConditionalInputs | CollectInvocation | IterateInvocation] = [
            *upstream_nodes,
            node,
        ]
        pending_node_ids = {source_node.id for source_node in pending_nodes}
        validated_node_ids: set[str] = set()
        entry_by_return = {spec.return_id: entry for entry, spec in self.branches.items()}
        while pending_nodes:
            source_node: BaseInvocation = pending_nodes.pop()
            if source_node.id in validated_node_ids:
                continue
            validated_node_ids.add(source_node.id)

            if isinstance(source_node, IterateInvocation):
                err = self._is_iterator_connection_valid(
                    source_node.id, collector_input_types_cache=collector_input_types_cache
                )
                if err is not None:
                    raise InvalidEdgeError(
                        f"Iterator input type does not match iterator output type ({source_node.id}): {err}"
                    )
                continue

            if isinstance(source_node, CollectInvocation):
                err = self._is_collector_connection_valid(
                    source_node.id, collector_input_types_cache=collector_input_types_cache
                )
                if err is not None:
                    raise InvalidEdgeError(
                        f"Collector output type does not match collector input type ({source_node.id}): {err}"
                    )
                output_field = COLLECTION_FIELD
            else:
                if isinstance(source_node, BranchReturnInvocation):
                    # An edit to either result socket affects the paired entry's final output.
                    entry = entry_by_return.get(source_node.id)
                    if entry is None:
                        continue
                    source_node = self.get_node(entry)
                if self._get_effective_output_connections(source_node.id, "value") is None:
                    continue
                output_field = "value"

            for output_edge in self._get_output_edges(source_node.id, output_field):
                destination_node = self.get_node(output_edge.destination.node_id)
                self._validate_edge_field_compatibility(
                    output_edge, source_node, destination_node, collector_input_types_cache
                )

                if isinstance(destination_node, _ConditionalInputs) and output_edge.destination.field in (
                    "true_input",
                    "false_input",
                ):
                    if destination_node.id not in pending_node_ids:
                        pending_nodes.append(destination_node)
                        pending_node_ids.add(destination_node.id)
                elif isinstance(destination_node, CollectInvocation) and output_edge.destination.field in (
                    ITEM_FIELD,
                    COLLECTION_FIELD,
                ):
                    if destination_node.id not in pending_node_ids:
                        pending_nodes.append(destination_node)
                        pending_node_ids.add(destination_node.id)
                elif (
                    isinstance(destination_node, IterateInvocation)
                    and output_edge.destination.field == COLLECTION_FIELD
                ):
                    if destination_node.id not in pending_node_ids:
                        pending_nodes.append(destination_node)
                        pending_node_ids.add(destination_node.id)

    def _extend_edges_unchecked(self, edges: Iterable[Edge]) -> None:
        """Adds trusted runtime edges without author-time graph validation.

        This is only for execution edges derived from an already-validated source graph. Runtime materialization
        preserves the source graph's direction and field connections, so repeating cycle, uniqueness, and type checks
        for every expanded edge is redundant and prohibitively expensive for large iterator collections.
        """
        new_edges = list(edges)
        list.extend(self.edges, new_edges)
        for edge in new_edges:
            self._add_edge_to_indexes(edge)

    def delete_edge(self, edge: Edge) -> None:
        """Deletes an edge from a graph"""

        try:
            list.remove(self.edges, edge)
            self._remove_edge_from_indexes(edge)
        except ValueError:
            pass

    def _validate_unique_node_ids(self) -> None:
        node_ids = [n.id for n in self.nodes.values()]
        seen = set()
        duplicate_node_ids = {nid for nid in node_ids if (nid in seen) or seen.add(nid)}
        if duplicate_node_ids:
            raise DuplicateNodeIdError(f"Node ids must be unique, found duplicates {duplicate_node_ids}")

    def _validate_node_id_mapping(self) -> None:
        for node_dict_id, node in self.nodes.items():
            if node_dict_id != node.id:
                raise NodeIdMismatchError(f"Node ids must match, got {node_dict_id} and {node.id}")

    def _validate_edge_nodes_and_fields(self) -> None:
        for edge in self.edges:
            source_node = self.nodes.get(edge.source.node_id, None)
            if source_node is None:
                raise NodeNotFoundError(f"Edge source node {edge.source.node_id} does not exist in the graph")

            destination_node = self.nodes.get(edge.destination.node_id, None)
            if destination_node is None:
                raise NodeNotFoundError(f"Edge destination node {edge.destination.node_id} does not exist in the graph")

            self._validate_reserved_edge_fields(edge, source_node, destination_node)
            if edge.source.field not in source_node.get_output_annotation().model_fields:
                raise NodeFieldNotFoundError(
                    f"Edge source field {edge.source.field} does not exist in node {edge.source.node_id}"
                )

            if edge.destination.field not in type(destination_node).model_fields:
                if isinstance(destination_node, CallSavedWorkflowInvocation) and is_call_saved_workflow_dynamic_input(
                    edge.destination.field
                ):
                    continue
                raise NodeFieldNotFoundError(
                    f"Edge destination field {edge.destination.field} does not exist in node {edge.destination.node_id}"
                )

    def _validate_branches(self, graph: "nx.DiGraph", new_edge: Edge | None = None) -> None:
        """Add branch precedence only to the validation DAG, never to the data edges used for hydration."""
        entry_by_return: dict[str, str] = {}
        owners: dict[str, tuple[str, str]] = {}
        forbidden = (
            BranchInvocation,
            BranchReturnInvocation,
            ForInvocation,
            ForReturnInvocation,
            IterateInvocation,
            WorkflowReturnInvocation,
        )
        for entry, spec in self.branches.items():
            if not isinstance(self.nodes.get(entry), BranchInvocation):
                raise InvalidEdgeError(f"Missing Branch entry '{entry}'")
            if (
                not isinstance(self.nodes.get(spec.return_id), BranchReturnInvocation)
                or spec.return_id in entry_by_return
            ):
                raise InvalidEdgeError(f"Branch '{entry}' requires its own Branch Return '{spec.return_id}'")
            if self.nodes[spec.return_id].branch_linkage is not None:
                raise InvalidEdgeError(f"Branch Return '{spec.return_id}.branch_linkage' cannot take a literal")
            entry_by_return[spec.return_id] = entry
            # At this point the entry's successors are its final value consumers, including a proposed wire.
            graph.add_edges_from((spec.return_id, target) for target in graph.successors(entry))
            graph.add_edge(entry, spec.return_id)
            for field, members in (("true_input", spec.true_members), ("false_input", spec.false_members)):
                if new_edge is None and (
                    len(self._get_input_edges(spec.return_id, field)) > 1
                    or getattr(self.nodes[spec.return_id], field) is not None
                ):
                    raise InvalidEdgeError(
                        f"Branch Return '{spec.return_id}.{field}' accepts at most one connection and no literal"
                    )
                for member in members:
                    if member in owners or member not in self.nodes or isinstance(self.nodes[member], forbidden):
                        raise InvalidEdgeError(f"Branch '{entry}' has invalid or repeated member '{member}'")
                    owners[member] = (spec.return_id, field)
                    graph.add_edge(entry, member)
                    graph.add_edge(member, spec.return_id)

        if new_edge is None:
            for node in self.nodes.values():
                if isinstance(node, BranchInvocation):
                    if node.id not in self.branches:
                        raise InvalidEdgeError(f"Unpaired Branch '{node.id}'")
                    if len(self._get_input_edges(node.id, "condition")) > 1:
                        raise InvalidEdgeError(f"Branch '{node.id}.condition' accepts at most one source")
                elif isinstance(node, BranchReturnInvocation) and node.id not in entry_by_return:
                    raise InvalidEdgeError(f"Unpaired Branch Return '{node.id}'")

        # A For's final values also depend on its ForReturn, even when the path back is a detached branch leaf.
        for_by_return: dict[str, str] = {}
        linkages = self._get_loop_linkage_edges()
        if new_edge is not None and new_edge.type == "loop_linkage":
            linkages.append(new_edge)
        for link in linkages:
            loop = self.nodes[link.source.node_id]
            for_by_return[link.destination.node_id] = loop.id
            outputs = self._get_for_final_output_edges(loop.id)
            if (
                new_edge is not None
                and new_edge.source.node_id == loop.id
                and get_output_field_scope(loop, new_edge.source.field) == OutputScope.Final
            ):
                outputs.append(new_edge)
            graph.add_edges_from((link.destination.node_id, edge.destination.node_id) for edge in outputs)
        if not nx.is_directed_acyclic_graph(graph):
            raise InvalidEdgeError(f"Branch precedence creates a cycle through {nx.find_cycle(graph)[0]}")
        for edge in self.edges if new_edge is None else (new_edge,):
            source, target = edge.source.node_id, edge.destination.node_id
            owner = owners.get(source)
            if owner is not None and owner != owners.get(target) and owner != (target, edge.destination.field):
                raise InvalidEdgeError(
                    f"Branch member '{source}' can leave its arm only through {owner[0]}.{owner[1]} ({edge})"
                )

        if any(isinstance(node, (ForInvocation, IterateInvocation)) for node in self.nodes.values()):
            self._validate_branch_frames(graph, owners.keys() | self.branches.keys() | entry_by_return.keys(), new_edge)
        self._validate_unwired_branch_results(entry_by_return, for_by_return, new_edge)

    def _validate_unwired_branch_results(
        self, entry_by_return: dict[str, str], for_by_return: dict[str, str], new_edge: Edge | None
    ) -> None:
        """Follow an unwired result, tracking how many collections enclose it along each path."""
        linked_return = (
            new_edge.destination.node_id if new_edge is not None and new_edge.type == "loop_linkage" else None
        )
        pending = [
            (entry, "value", 0, new_edge is None)
            for return_id, entry in entry_by_return.items()
            if len(self._get_input_edges(return_id)) < 2
        ]
        visited: set[tuple[str, str, int, bool]] = set()
        while pending:
            source = pending.pop()
            if source in visited:
                continue
            visited.add(source)
            node_id, field, depth, affected = source
            outputs = self._get_output_edges(node_id, field)
            if new_edge is not None and (new_edge.source.node_id, new_edge.source.field) == (node_id, field):
                outputs.append(new_edge)
            for edge in outputs:
                node = self.nodes[edge.destination.node_id]
                port = edge.destination.field
                # During edits, only validate paths through the proposed wire. Other arms may still be under construction.
                check = affected or edge is new_edge
                if check and not _accepts_unwired_result(node, port, depth):
                    raise InvalidEdgeError(f"Unwired Branch result may be None ({edge})")
                if isinstance(node, _ConditionalInputs) and port in ("true_input", "false_input"):
                    pending.append((entry_by_return.get(node.id, node.id), "value", depth, check))
                elif isinstance(node, CollectInvocation) and (
                    port == ITEM_FIELD or (port == COLLECTION_FIELD and depth)
                ):
                    pending.append((node.id, COLLECTION_FIELD, depth + (port == ITEM_FIELD), check))
                elif (
                    depth
                    and port in ("first", "second")
                    and isinstance(
                        node, (CollectionConcatInvocation, CollectionZipInvocation, CollectionCartesianInvocation)
                    )
                ):
                    pending.append(
                        (node.id, COLLECTION_FIELD, depth + (not isinstance(node, CollectionConcatInvocation)), check)
                    )
                elif isinstance(node, (IterateInvocation, ForInvocation)) and port == COLLECTION_FIELD and depth:
                    pending.append((node.id, ITEM_FIELD, depth - 1, check))
                elif isinstance(node, ForReturnInvocation) and port == "output" and node.id in for_by_return:
                    pending.append(
                        (for_by_return[node.id], "output_collection", depth + 1, check or node.id == linked_return)
                    )

    def _validate_branch_frames(self, graph: "nx.DiGraph", scoped: set[str], new_edge: Edge | None) -> None:
        # Collect.item closes one Iterate stream. Only a For's final outputs leave its body.
        inside_for: set[str] = set()
        depths: dict[str, int] = {}
        for node_id in nx.topological_sort(graph):
            inputs = self._get_input_edges(node_id)
            if new_edge is not None and new_edge.type == "default" and new_edge.destination.node_id == node_id:
                inputs.append(new_edge)
            depth = 0
            for edge in inputs:
                source = self.nodes[edge.source.node_id]
                incoming = depths[source.id]
                final = (
                    isinstance(source, ForInvocation)
                    and get_output_field_scope(source, edge.source.field) == OutputScope.Final
                )
                if source.id in inside_for or (isinstance(source, ForInvocation) and not final):
                    inside_for.add(node_id)
                    break
                if isinstance(source, IterateInvocation):
                    incoming += 1
                if (
                    not final
                    and isinstance(self.nodes[node_id], CollectInvocation)
                    and edge.destination.field == ITEM_FIELD
                ):
                    incoming -= 1
                depth = max(depth, incoming)
            if node_id in scoped and (depth or node_id in inside_for):
                raise InvalidEdgeError(f"Branch node '{node_id}' must be in the root frame")
            depths[node_id] = depth

    def _validate_graph_is_acyclic(self) -> None:
        graph = self.nx_graph_flat()
        if self.branches:
            self._validate_branches(graph)
            return
        if not nx.is_directed_acyclic_graph(graph):
            raise CyclicalGraphError("Graph contains cycles")

    def _validate_edge_type_compatibility(self, collector_input_types_cache: _CollectorInputTypesCache) -> None:
        for edge in self.edges:
            destination_node = self.get_node(edge.destination.node_id)
            if isinstance(destination_node, CallSavedWorkflowInvocation) and is_call_saved_workflow_dynamic_input(
                edge.destination.field
            ):
                continue
            self._validate_edge_not_to_direct_input(edge, destination_node)
            source_node = self.get_node(edge.source.node_id)
            if not self._are_effective_connections_compatible(
                source_node, edge.source.field, destination_node, edge.destination.field, collector_input_types_cache
            ):
                raise InvalidEdgeError(f"Edge source and target types do not match ({edge})")

    def _validate_special_nodes(self, collector_input_types_cache: _CollectorInputTypesCache) -> None:
        # TODO: may need to validate all iterators & collectors in subgraphs so edge connections in parent graphs will be available
        self._validate_for_loop_linkages()
        loop_topology: "LoopTopology | None" = None

        def get_loop_topology() -> "LoopTopology":
            nonlocal loop_topology
            if loop_topology is None:
                # Imported here only to break the cycle: graph_loop_topology imports this module.
                from invokeai.app.services.shared.graph_loop_topology import LoopTopology

                loop_topology = LoopTopology.classify(self, self.nx_graph_flat())
            return loop_topology

        for node in self.nodes.values():
            if not self.branches and isinstance(node, (BranchInvocation, BranchReturnInvocation)):
                raise InvalidEdgeError(f"Unpaired Branch boundary '{node.id}'")
            if isinstance(node, IterateInvocation):
                err = self._is_iterator_connection_valid(
                    node.id, collector_input_types_cache=collector_input_types_cache
                )
                if err is not None:
                    raise InvalidEdgeError(f"Invalid iterator node ({node.id}): {err}")
            if isinstance(node, CollectInvocation):
                err = self._is_collector_connection_valid(
                    node.id, collector_input_types_cache=collector_input_types_cache
                )
                if err is not None:
                    raise InvalidEdgeError(f"Invalid collector node ({node.id}): {err}")
            if isinstance(node, ForInvocation):
                err = self._is_for_connection_valid(node.id, get_loop_topology())
                if err is not None:
                    raise InvalidEdgeError(f"Invalid For node ({node.id}): {err}")
            if isinstance(node, ForReturnInvocation):
                err = self._is_for_return_connection_valid(node.id, get_loop_topology())
                if err is not None:
                    raise InvalidEdgeError(f"Invalid ForReturn node ({node.id}): {err}")

    def _validate_for_loop_linkages(self) -> None:
        """Validates the required non-data association between each For and its ForReturn."""
        for_nodes = [node for node in self.nodes.values() if isinstance(node, ForInvocation)]
        return_nodes = [node for node in self.nodes.values() if isinstance(node, ForReturnInvocation)]
        linkage_edges = self._get_loop_linkage_edges()

        for edge in linkage_edges:
            source_node = self.nodes.get(edge.source.node_id)
            destination_node = self.nodes.get(edge.destination.node_id)
            if (
                not isinstance(source_node, ForInvocation)
                or not isinstance(destination_node, ForReturnInvocation)
                or edge.source.field != LOOP_LINKAGE_FIELD
                or edge.destination.field != LOOP_LINKAGE_FIELD
            ):
                raise InvalidEdgeError(f"Invalid loop linkage ({edge})")

        for node in for_nodes:
            matching_edges = [edge for edge in linkage_edges if edge.source.node_id == node.id]
            if len(matching_edges) != 1:
                raise InvalidEdgeError(f"For '{node.id}' must have exactly one loop linkage")
        for node in return_nodes:
            matching_edges = [edge for edge in linkage_edges if edge.destination.node_id == node.id]
            if len(matching_edges) != 1:
                raise InvalidEdgeError(f"ForReturn '{node.id}' must have exactly one loop linkage")

    def validate_self(self) -> None:
        """
        Validates the graph.

        Raises an exception if the graph is invalid:
        - `DuplicateNodeIdError`
        - `NodeIdMismatchError`
        - `InvalidSubGraphError`
        - `NodeNotFoundError`
        - `NodeFieldNotFoundError`
        - `CyclicalGraphError`
        - `InvalidEdgeError`
        """

        self._validate_unique_node_ids()
        self._validate_node_id_mapping()
        self._validate_edge_nodes_and_fields()
        self._validate_graph_is_acyclic()
        collector_input_types_cache: _CollectorInputTypesCache = {}
        self._validate_edge_type_compatibility(collector_input_types_cache)
        self._validate_special_nodes(collector_input_types_cache)
        return None

    def is_valid(self) -> bool:
        """
        Checks if the graph is valid.

        Raises `UnknownGraphValidationError` if there is a problem validating the graph (not a validation error).
        """
        try:
            self.validate_self()
            return True
        except (
            DuplicateNodeIdError,
            NodeIdMismatchError,
            NodeNotFoundError,
            NodeFieldNotFoundError,
            CyclicalGraphError,
            InvalidEdgeError,
        ):
            return False
        except Exception as e:
            raise UnknownGraphValidationError(f"Problem validating graph {e}") from e

    def _is_destination_field_Any(self, edge: Edge) -> bool:
        """Checks if the destination field for an edge is of type typing.Any"""
        return get_input_field_type(self.get_node(edge.destination.node_id), edge.destination.field) == Any

    def _is_destination_field_list_of_Any(self, edge: Edge) -> bool:
        """Checks if the destination field for an edge is of type typing.Any"""
        return get_input_field_type(self.get_node(edge.destination.node_id), edge.destination.field) == list[Any]

    def _get_edge_nodes(self, edge: Edge) -> tuple[BaseInvocation, BaseInvocation]:
        try:
            return self.get_node(edge.source.node_id), self.get_node(edge.destination.node_id)
        except NodeNotFoundError:
            raise InvalidEdgeError(f"One or both nodes don't exist ({edge})")

    def _validate_edge_destination_uniqueness(self, edge: Edge, destination_node: BaseInvocation) -> None:
        input_edges = self._get_input_edges(edge.destination.node_id, edge.destination.field)
        if len(input_edges) > 0 and (
            not isinstance(destination_node, CollectInvocation) or edge.destination.field != ITEM_FIELD
        ):
            raise InvalidEdgeError(f"Edge already exists ({edge})")

    def _validate_edge_would_not_create_cycle(self, edge: Edge) -> None:
        graph = self.nx_graph_flat()
        graph.add_edge(edge.source.node_id, edge.destination.node_id)
        if self.branches:
            self._validate_branches(graph, edge)
            return
        if not nx.is_directed_acyclic_graph(graph):
            raise InvalidEdgeError(f"Edge creates a cycle in the graph ({edge})")

    def _validate_edge_field_compatibility(
        self,
        edge: Edge,
        source_node: BaseInvocation,
        destination_node: BaseInvocation,
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> None:
        if isinstance(destination_node, CallSavedWorkflowInvocation) and is_call_saved_workflow_dynamic_input(
            edge.destination.field
        ):
            return
        self._validate_edge_not_to_direct_input(edge, destination_node)
        if not self._are_effective_connections_compatible(
            source_node,
            edge.source.field,
            destination_node,
            edge.destination.field,
            collector_input_types_cache,
        ):
            raise InvalidEdgeError(f"Field types are incompatible ({edge})")

    def _validate_edge_not_to_direct_input(self, edge: Edge, destination_node: BaseInvocation) -> None:
        destination_field = type(destination_node).model_fields.get(edge.destination.field)
        if destination_field is not None:
            json_schema_extra = destination_field.json_schema_extra
            if isinstance(json_schema_extra, dict) and json_schema_extra.get("input") == Input.Direct:
                raise InvalidEdgeError(f"Cannot connect to direct input ({edge})")

    def _validate_reserved_edge_fields(
        self, edge: Edge, source_node: BaseInvocation, destination_node: BaseInvocation
    ) -> None:
        if BRANCH_LINKAGE_FIELD in (edge.source.field, edge.destination.field):
            raise InvalidEdgeError(f"The branch_linkage field is reserved for Branch pairing ({edge})")
        if isinstance(source_node, BranchReturnInvocation) or (
            isinstance(source_node, BranchInvocation) and edge.source.field != "value"
        ):
            raise InvalidEdgeError(f"Invalid Branch output ({edge})")
        if (isinstance(destination_node, BranchInvocation) and edge.destination.field != "condition") or (
            isinstance(destination_node, BranchReturnInvocation)
            and edge.destination.field not in ("true_input", "false_input")
        ):
            raise InvalidEdgeError(f"Invalid Branch input ({edge})")
        if edge.type == "default" and (
            edge.source.field == LOOP_LINKAGE_FIELD or edge.destination.field == LOOP_LINKAGE_FIELD
        ):
            raise InvalidEdgeError(f"The loop_linkage field must use a loop_linkage edge ({edge})")

    def _validate_loop_linkage_edge(
        self, edge: Edge, source_node: BaseInvocation, destination_node: BaseInvocation
    ) -> None:
        if (
            not isinstance(source_node, ForInvocation)
            or not isinstance(destination_node, ForReturnInvocation)
            or edge.source.field != LOOP_LINKAGE_FIELD
            or edge.destination.field != LOOP_LINKAGE_FIELD
        ):
            raise InvalidEdgeError(f"Invalid loop linkage ({edge})")

        if any(existing_edge.source.node_id == source_node.id for existing_edge in self._get_loop_linkage_edges()):
            raise InvalidEdgeError(f"For node already has a loop linkage ({edge})")
        if any(
            existing_edge.destination.node_id == destination_node.id for existing_edge in self._get_loop_linkage_edges()
        ):
            raise InvalidEdgeError(f"ForReturn node already has a loop linkage ({edge})")

    def _validate_iterator_edge_rules(
        self, edge: Edge, source_node: BaseInvocation, destination_node: BaseInvocation
    ) -> None:
        if isinstance(destination_node, IterateInvocation) and edge.destination.field == COLLECTION_FIELD:
            err = self._is_iterator_connection_valid(edge.destination.node_id, new_input=edge.source)
            if err is not None:
                raise InvalidEdgeError(f"Iterator input type does not match iterator output type ({edge}): {err}")

        if isinstance(source_node, IterateInvocation) and edge.source.field == ITEM_FIELD:
            err = self._is_iterator_connection_valid(edge.source.node_id, new_output=edge.destination)
            if err is not None:
                raise InvalidEdgeError(f"Iterator output type does not match iterator input type ({edge}): {err}")

    def _validate_collector_edge_rules(
        self,
        edge: Edge,
        source_node: BaseInvocation,
        destination_node: BaseInvocation,
        allow_inputless_source_collector: bool,
    ) -> None:
        if isinstance(destination_node, CollectInvocation) and edge.destination.field in (ITEM_FIELD, COLLECTION_FIELD):
            err = self._is_collector_connection_valid(
                edge.destination.node_id,
                new_input=edge.source,
                new_input_field=edge.destination.field,
                validate_downstream_outputs=False,
            )
            if err is not None:
                raise InvalidEdgeError(f"Collector output type does not match collector input type ({edge}): {err}")

        if (
            isinstance(source_node, CollectInvocation)
            and edge.source.field == COLLECTION_FIELD
            and not self._is_destination_field_list_of_Any(edge)
            and not self._is_destination_field_Any(edge)
        ):
            if allow_inputless_source_collector and not any(
                edge.destination.node_id == source_node.id for edge in self.edges
            ):
                return
            err = self._is_collector_connection_valid(
                edge.source.node_id, new_output=edge.destination, validate_downstream_outputs=False
            )
            if err is not None:
                raise InvalidEdgeError(f"Collector input type does not match collector output type ({edge}): {err}")

    def _validate_edge(self, edge: Edge, allow_inputless_source_collector: bool = False) -> BaseInvocation:
        """Validate a new edge and return its destination for post-insertion validation."""
        source_node, destination_node = self._get_edge_nodes(edge)
        self._validate_reserved_edge_fields(edge, source_node, destination_node)
        if edge.type == "loop_linkage":
            self._validate_loop_linkage_edge(edge, source_node, destination_node)
            if self.branches:
                self._validate_branches(self.nx_graph_flat(), edge)
            return destination_node
        self._validate_edge_destination_uniqueness(edge, destination_node)
        self._validate_edge_would_not_create_cycle(edge)
        self._validate_edge_field_compatibility(edge, source_node, destination_node)
        self._validate_iterator_edge_rules(edge, source_node, destination_node)
        self._validate_collector_edge_rules(edge, source_node, destination_node, allow_inputless_source_collector)
        return destination_node

    def has_node(self, node_id: str) -> bool:
        """Determines whether or not a node exists in the graph."""
        try:
            _ = self.get_node(node_id)
            return True
        except NodeNotFoundError:
            return False

    def get_node(self, node_id: str) -> BaseInvocation:
        """Gets a node from the graph."""
        try:
            return self.nodes[node_id]
        except KeyError as e:
            raise NodeNotFoundError(f"Node {node_id} not found in graph") from e

    def update_node(self, node_id: str, new_node: BaseInvocation) -> None:
        """Updates a node in the graph."""
        node = self.nodes[node_id]

        # Ensure the node type matches the new node
        if type(node) is not type(new_node):
            raise TypeError(f"Node {node_id} is type {type(node)} but new node is type {type(new_node)}")

        # Ensure the new id is either the same or is not in the graph
        if new_node.id != node.id and self.has_node(new_node.id):
            raise NodeAlreadyInGraphError(f"Node with id {new_node.id} already exists in graph")

        if new_node.id == node.id:
            self.nodes[new_node.id] = new_node
            return

        original_nodes = self.nodes.copy()
        original_edges = list(self.edges)
        original_branches = self.branches

        try:
            if self.branches:
                renamed = {node_id: new_node.id}
                self.branches = {
                    renamed.get(entry, entry): BranchSpec(
                        return_id=renamed.get(spec.return_id, spec.return_id),
                        true_members=[renamed.get(member, member) for member in spec.true_members],
                        false_members=[renamed.get(member, member) for member in spec.false_members],
                    )
                    for entry, spec in self.branches.items()
                }
            # Set the new node in the graph
            self.nodes[new_node.id] = new_node
            input_edges = self._get_input_edges(node_id, include_loop_linkage=True)
            output_edges = self._get_output_edges(node_id, include_loop_linkage=True)

            # Delete node and all edges
            self.delete_node(node_id)

            # Create new edges for each input and output
            for edge in input_edges:
                self.add_edge(
                    Edge(
                        type=edge.type,
                        source=edge.source,
                        destination=EdgeConnection(node_id=new_node.id, field=edge.destination.field),
                    )
                )

            for edge in output_edges:
                self.add_edge(
                    Edge(
                        type=edge.type,
                        source=EdgeConnection(node_id=new_node.id, field=edge.source.field),
                        destination=edge.destination,
                    )
                )
        except Exception:
            self.nodes.clear()
            self.nodes.update(original_nodes)
            self.edges[:] = original_edges
            self.branches = original_branches
            raise

    def _get_invocation_input_graph(self, invocation: BaseInvocation) -> "Graph":
        """Record resolved invocation inputs and ordinary ancestors, stopping at batch/control boundaries."""
        nodes = {invocation.id: invocation}
        edges: list[Edge] = []
        pending = [invocation.id]
        boundaries = (
            IterateInvocation,
            CollectInvocation,
            IfInvocation,
            BranchInvocation,
            BranchReturnInvocation,
            ForInvocation,
            ForReturnInvocation,
            CallSavedWorkflowInvocation,
        )
        while pending:
            node_id = pending.pop()
            if isinstance(nodes[node_id], boundaries):
                continue
            for edge in self._get_input_edges(node_id):
                ancestor = self.nodes[edge.source.node_id]
                if (
                    isinstance(ancestor, boundaries)
                    or isinstance(getattr(nodes[node_id], edge.destination.field), list)
                    or is_list_or_contains_list(get_output_field_type(ancestor, edge.source.field))
                ):
                    continue
                edges.append(edge)
                if ancestor.id not in nodes:
                    nodes[ancestor.id] = ancestor
                    pending.append(ancestor.id)
        return Graph(id=self.id, nodes=nodes, edges=edges)

    def _get_input_edges(
        self, node_id: str, field: Optional[str] = None, *, include_loop_linkage: bool = False
    ) -> list[Edge]:
        """Gets all input edges for a node. If field is provided, only edges to that field are returned."""

        self._ensure_edge_indexes()
        indexes = self.__pydantic_private__["_edge_indexes"]
        assert indexes.input_edges_by_node is not None
        edges = indexes.input_edges_by_node.get(node_id, [])
        if not include_loop_linkage:
            edges = [edge for edge in edges if edge.type == "default"]

        if field is None:
            return list(edges)

        filtered_edges = [e for e in edges if e.destination.field == field]

        return filtered_edges

    def _get_output_edges(
        self, node_id: str, field: Optional[str] = None, *, include_loop_linkage: bool = False
    ) -> list[Edge]:
        """Gets all output edges for a node. If field is provided, only edges from that field are returned."""
        self._ensure_edge_indexes()
        indexes = self.__pydantic_private__["_edge_indexes"]
        assert indexes.output_edges_by_node is not None
        edges = indexes.output_edges_by_node.get(node_id, [])
        if not include_loop_linkage:
            edges = [edge for edge in edges if edge.type == "default"]

        if field is None:
            return list(edges)

        filtered_edges = [e for e in edges if e.source.field == field]

        return filtered_edges

    def _get_loop_linkage_edges(self, node_id: str | None = None) -> list[Edge]:
        edges = [edge for edge in self.edges if edge.type == "loop_linkage"]
        if node_id is None:
            return edges
        return [edge for edge in edges if edge.source.node_id == node_id or edge.destination.node_id == node_id]

    def _get_linked_for_return_id(self, for_node_id: str) -> str | None:
        linkage_edges = [
            edge for edge in self._get_loop_linkage_edges(for_node_id) if edge.source.node_id == for_node_id
        ]
        if len(linkage_edges) != 1:
            return None
        return linkage_edges[0].destination.node_id

    def _get_for_iteration_output_edges(self, node_id: str) -> list[Edge]:
        node = self.get_node(node_id)
        return [
            edge
            for edge in self._get_output_edges(node_id)
            if get_output_field_scope(node, edge.source.field) == OutputScope.Iteration
        ]

    def _get_for_final_output_edges(self, node_id: str) -> list[Edge]:
        node = self.get_node(node_id)
        return [
            edge
            for edge in self._get_output_edges(node_id)
            if get_output_field_scope(node, edge.source.field) == OutputScope.Final
        ]

    def _get_for_reachable_body_nodes(self, iteration_edges: list[Edge], graph: "nx.DiGraph") -> set[str]:
        body_nodes: set[str] = set()
        for edge in iteration_edges:
            body_nodes.add(edge.destination.node_id)
            body_nodes.update(nx.descendants(graph, edge.destination.node_id))
        return body_nodes

    def _get_for_body_path_nodes(
        self, reachable_body_nodes: set[str], return_node_id: str, graph: "nx.DiGraph"
    ) -> set[str]:
        return (reachable_body_nodes & nx.ancestors(graph, return_node_id)) | {return_node_id}

    def _get_for_body_path_to_return(self, node_id: str, graph: "nx.DiGraph") -> tuple[set[str], str] | None:
        """Resolve the runtime body path to its owning ForReturn.

        The loop linkage identifies the return endpoint. The ordinary body graph still determines whether that return
        is reachable from an iteration output and which nodes belong to the body.
        """
        iteration_edges = self._get_for_iteration_output_edges(node_id)
        if len(iteration_edges) == 0:
            return None

        reachable_body_nodes = self._get_for_reachable_body_nodes(iteration_edges, graph)
        return_node_id = self._get_linked_for_return_id(node_id)
        if return_node_id is None or return_node_id not in reachable_body_nodes:
            return None

        return self._get_for_body_path_nodes(reachable_body_nodes, return_node_id, graph), return_node_id

    def _is_for_connection_valid(self, node_id: str, loop_topology: "LoopTopology") -> str | None:
        if len(self._get_input_edges(node_id, COLLECTION_FIELD)) > 1:
            return "For loop may have only one collection input edge"
        if len(self._get_input_edges(node_id, "state")) > 1:
            return "For loop may have only one state input edge"

        iteration_edges = self._get_for_iteration_output_edges(node_id)
        if len(iteration_edges) == 0:
            return "For loop must have at least one iteration output edge"

        graph = loop_topology.flat_graph
        reachable_body_nodes = self._get_for_reachable_body_nodes(iteration_edges, graph)

        nested_for_node_ids = [
            body_node_id
            for body_node_id in reachable_body_nodes
            if body_node_id != node_id
            and isinstance(self.get_node(body_node_id), ForInvocation)
            and not any(
                other_body_node_id != body_node_id
                and isinstance(self.get_node(other_body_node_id), ForInvocation)
                and nx.has_path(graph, other_body_node_id, body_node_id)
                for other_body_node_id in reachable_body_nodes
            )
        ]
        nested_body = loop_topology.nested_for_body(node_id) if nested_for_node_ids else None
        if nested_for_node_ids and nested_body is None:
            return "Nested For loops require one linked inner For with a matching ForReturn"

        if nested_body is not None:
            body_path_nodes = nested_body.body_path_nodes
            return_node_id = nested_body.outer_return_id
        else:
            return_node_id = self._get_linked_for_return_id(node_id)
            if return_node_id is None or return_node_id not in reachable_body_nodes:
                return "For loop body must expose exactly one matching ForReturn"
            body_path_nodes = self._get_for_body_path_nodes(reachable_body_nodes, return_node_id, graph)

        unterminated_body_nodes = reachable_body_nodes - body_path_nodes
        if len(unterminated_body_nodes) > 0:
            return "For loop body paths must terminate at the matching ForReturn and not escape the loop body"

        if any(isinstance(self.get_node(body_node_id), IterateInvocation) for body_node_id in body_path_nodes):
            if (
                loop_topology.nested_iterate_body(node_id) is None
                and loop_topology.nested_iterate_chain(node_id) is None
            ):
                return "Iterate nodes inside For loop bodies are unsupported"

        for body_node_id in body_path_nodes:
            for edge in self._get_input_edges(body_node_id):
                source_node_id = edge.source.node_id
                if source_node_id == node_id or source_node_id in body_path_nodes:
                    continue
                active_source_scope = nx.ancestors(graph, source_node_id) | {source_node_id}
                if any(isinstance(self.get_node(source_id), IterateInvocation) for source_id in active_source_scope):
                    return "For loop body does not support iterator-derived external inputs"

        for edge in self._get_for_final_output_edges(node_id):
            if edge.destination.node_id in body_path_nodes or nx.has_path(
                graph, edge.destination.node_id, return_node_id
            ):
                return "final-scoped For outputs cannot feed the loop body"

        for body_node_id in body_path_nodes:
            if body_node_id == return_node_id:
                continue
            for edge in self._get_output_edges(body_node_id):
                if edge.destination.node_id not in body_path_nodes:
                    return "For loop body paths must not escape before the matching ForReturn"

        return None

    def _is_for_return_connection_valid(self, node_id: str, loop_topology: "LoopTopology") -> str | None:
        matching_for_node_ids = [
            loop_node_id
            for loop_node_id, (_body_path_nodes, return_node_id) in loop_topology.for_body_paths.items()
            if return_node_id == node_id
        ]
        if len(matching_for_node_ids) != 1:
            return "ForReturn must belong to exactly one matching For"

        if (
            len(self._get_input_edges(node_id, "output")) > 1
            or len(self._get_input_edges(node_id, "state")) > 1
            or len(self._get_input_edges(node_id, "continue_condition")) > 1
        ):
            return "ForReturn may have only one input edge per field"
        return None

    def _is_iterator_connection_valid(
        self,
        node_id: str,
        new_input: Optional[EdgeConnection] = None,
        new_output: Optional[EdgeConnection] = None,
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> str | None:
        inputs = [e.source for e in self._get_input_edges(node_id, COLLECTION_FIELD)]
        outputs = [e.destination for e in self._get_output_edges(node_id, ITEM_FIELD)]

        if new_input is not None:
            inputs.append(new_input)
        if new_output is not None:
            outputs.append(new_output)

        return self._validate_iterator_connections(inputs, outputs, collector_input_types_cache)

    def _validate_iterator_connections(
        self,
        inputs: list[EdgeConnection],
        outputs: list[EdgeConnection],
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> str | None:
        presence_error = self._validate_iterator_input_presence(inputs)
        if presence_error is not None:
            return presence_error

        input_node = self.get_node(inputs[0].node_id)
        input_sources = self._get_effective_output_connections(inputs[0].node_id, inputs[0].field)
        input_field_types = (
            [get_output_field_type(self.get_node(source.node_id), source.field) for source in input_sources]
            if input_sources is not None
            else [get_output_field_type(input_node, inputs[0].field)]
        )
        output_field_types = self._get_iterator_output_field_types(outputs)

        for input_field_type in input_field_types:
            input_type_error = self._validate_iterator_input_type(input_field_type)
            if input_type_error is not None:
                return input_type_error

            output_type_error = self._validate_iterator_output_types(input_field_type, output_field_types)
            if output_type_error is not None:
                return output_type_error

        if input_sources is None:
            return self._validate_iterator_collector_input(input_node, output_field_types, collector_input_types_cache)

        for source in input_sources:
            collector_input_error = self._validate_iterator_collector_input(
                self.get_node(source.node_id), output_field_types, collector_input_types_cache
            )
            if collector_input_error is not None:
                return collector_input_error
        return None

    def _validate_iterator_input_presence(self, inputs: list[EdgeConnection]) -> str | None:
        if len(inputs) == 0:
            return "Iterator must have a collection input edge"
        if len(inputs) > 1:
            return "Iterator may only have one input edge"
        return None

    def _get_iterator_output_field_types(self, outputs: list[EdgeConnection]) -> list[Any]:
        return [get_input_field_type(self.get_node(e.node_id), e.field) for e in outputs]

    def _validate_iterator_input_type(self, input_field_type: Any) -> str | None:
        if get_origin(input_field_type) is not list:
            return "Iterator input must be a collection"
        return None

    def _validate_iterator_output_types(self, input_field_type: Any, output_field_types: list[Any]) -> str | None:
        input_field_item_type = get_args(input_field_type)[0]
        if not all(are_connection_types_compatible(input_field_item_type, t) for t in output_field_types):
            return "Iterator outputs must connect to an input with a matching type"
        return None

    def _validate_iterator_collector_input(
        self,
        input_node: BaseInvocation,
        output_field_types: list[Any],
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> str | None:
        if not isinstance(input_node, CollectInvocation):
            return None

        input_root_type = self._get_collector_input_root_type(input_node.id, collector_input_types_cache)
        if input_root_type is None:
            return "Iterator input collector must have at least one item or collection input edge"
        if not all(are_connection_types_compatible(input_root_type, t) for t in output_field_types):
            return "Iterator collection type must match all iterator output types"
        return None

    def _get_effective_output_connections(self, node_id: str, field: str) -> dict[EdgeConnection, bool] | None:
        """Resolve each source port and whether any path from it passes through a structured Branch.

        Return None to fall back to the declared port type. Callers validate acyclicity before resolving connections.
        """
        output = EdgeConnection(node_id=node_id, field=field)
        # A None flag seeks an upstream Branch without inferring ordinary types through a partial If.
        pending: list[tuple[EdgeConnection, bool | None]] = [(output, False)]
        visited: set[tuple[EdgeConnection, bool | None]] = set()
        sources: dict[EdgeConnection, bool] = {}
        unresolved_if = False
        while pending:
            state = pending.pop()
            if state in visited:
                continue
            visited.add(state)
            source, from_branch = state

            node = self.get_node(source.node_id)
            if not isinstance(node, _ConditionalValue) or source.field != "value":
                if from_branch is not None:
                    sources[source] = from_branch or sources.get(source, False)
                continue

            input_id = source.node_id
            if isinstance(node, BranchInvocation):
                if input_id not in self.branches:
                    return None
                input_id = self.branches[input_id].return_id
                from_branch = True
            arm_sources: list[EdgeConnection] = []
            for branch_field in ("true_input", "false_input"):
                branch_edges = self._get_input_edges(input_id, branch_field)
                if len(branch_edges) == 1:
                    arm_sources.append(branch_edges[0].source)
                elif isinstance(node, BranchInvocation):
                    if branch_edges:
                        return None
                elif not self.branches:
                    return None
                else:
                    if from_branch is True:
                        sources[source] = True
                    elif from_branch is False:
                        unresolved_if = True
                    from_branch = None

            pending.extend((arm_source, from_branch) for arm_source in reversed(arm_sources))

        if unresolved_if:
            # Preserve the declared If type, alongside known sources that passed through a Branch.
            sources = {source: True for source, from_branch in sources.items() if from_branch}
            if not sources:
                return None
            sources[output] = False
        return sources

    def _get_effective_output_field_types(self, node_id: str, field: str) -> set[Any]:
        node = self.get_node(node_id)
        if not isinstance(node, _ConditionalValue) or field != "value":
            return {get_output_field_type(node, field)}

        sources = self._get_effective_output_connections(node_id, field)
        if sources is None:
            return {Any}

        source_types = {
            (get_output_field_type(self.get_node(source.node_id), source.field), from_branch)
            for source, from_branch in sources.items()
        }
        if isinstance(node, IfInvocation) and any(is_any(source_type) for source_type, _ in source_types):
            return {Any} | {source_type for source_type, from_branch in source_types if from_branch}
        return {source_type for source_type, _ in source_types} or {Any}

    def _are_effective_connections_compatible(
        self,
        source_node: BaseInvocation,
        source_field: str,
        destination_node: BaseInvocation,
        destination_field: str,
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> bool:
        """Check every possible arm against a target while preserving compatibility hooks."""
        if not isinstance(source_node, _ConditionalValue) or source_field != "value":
            if isinstance(destination_node, BranchInvocation) and is_list_or_contains_list(
                get_output_field_type(source_node, source_field)
            ):
                return False
            return are_connections_compatible(source_node, source_field, destination_node, destination_field)
        sources = self._get_effective_output_connections(source_node.id, source_field)
        if sources is None:
            return are_connections_compatible(source_node, source_field, destination_node, destination_field)

        destination_type = get_input_field_type(destination_node, destination_field)
        destination_item_types = extract_collection_item_types(destination_type)
        check_collector_roots = bool(destination_item_types) and Any not in destination_item_types
        for source, from_branch in sources.items():
            branch_node = self.get_node(source.node_id)
            if from_branch or isinstance(destination_node, BranchInvocation):
                # The general compatibility hook also accepts a list's element type as a scalar.
                branch_type = get_output_field_type(branch_node, source.field)
                if get_origin(branch_type) is list and not (
                    is_any(destination_type) or is_list_or_contains_list(destination_type)
                ):
                    return False
                if get_origin(destination_type) is list and not (
                    is_any(branch_type) or is_list_or_contains_list(branch_type)
                ):
                    return False
            if not are_connections_compatible(branch_node, source.field, destination_node, destination_field):
                return False
            if (
                check_collector_roots
                and isinstance(branch_node, CollectInvocation)
                and source.field == COLLECTION_FIELD
            ):
                branch_root_type = self._get_collector_input_root_type(branch_node.id, collector_input_types_cache)
                if branch_root_type is not None and not any(
                    are_connection_types_compatible(branch_root_type, item_type) for item_type in destination_item_types
                ):
                    return False
        return True

    def _resolve_collector_input_types(
        self,
        node_id: str,
        visited: Optional[set[str]] = None,
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> set[Any]:
        """Resolves possible item types for a collector's inputs, recursively following chained collectors."""
        if collector_input_types_cache is None:
            collector_input_types_cache = {}
        if node_id in collector_input_types_cache:
            return set(collector_input_types_cache[node_id])
        if visited is None:
            visited = set()
        if node_id in visited:
            return set()
        visited.add(node_id)

        input_types: set[Any] = set()

        for edge in self._get_input_edges(node_id, ITEM_FIELD):
            input_field_types = list(self._get_effective_output_field_types(edge.source.node_id, edge.source.field))
            input_types.update(self._resolve_item_input_types(input_field_types))

        input_types.update(
            self._resolve_collection_input_types(
                [edge.source for edge in self._get_input_edges(node_id, COLLECTION_FIELD)],
                visited,
                collector_input_types_cache,
            )
        )

        collector_input_types_cache[node_id] = set(input_types)
        return input_types

    def _get_type_tree_root_types(self, input_types: set[Any]) -> list[Any]:
        type_tree = nx.DiGraph()
        type_tree.add_nodes_from(input_types)
        type_tree.add_edges_from([e for e in itertools.permutations(input_types, 2) if _is_subtype(e[1], e[0])])
        type_degrees = type_tree.in_degree(type_tree.nodes)
        return [t[0] for t in type_degrees if t[1] == 0]  # type: ignore

    def _get_collector_input_root_type(
        self, node_id: str, collector_input_types_cache: _CollectorInputTypesCache | None = None
    ) -> Any | None:
        input_types = self._resolve_collector_input_types(
            node_id, collector_input_types_cache=collector_input_types_cache
        )
        has_multiple_root_types, input_root_type = self._get_collector_input_root_type_from_resolved_types(input_types)
        if has_multiple_root_types:
            return Any
        if input_root_type is not None:
            return input_root_type
        if Any in input_types:
            return Any
        return None

    def _get_collector_connections(
        self,
        node_id: str,
        new_input: Optional[EdgeConnection] = None,
        new_input_field: Optional[str] = None,
        new_output: Optional[EdgeConnection] = None,
    ) -> tuple[list[EdgeConnection], list[EdgeConnection], list[EdgeConnection]]:
        item_inputs = [e.source for e in self._get_input_edges(node_id, ITEM_FIELD)]
        collection_inputs = [e.source for e in self._get_input_edges(node_id, COLLECTION_FIELD)]
        outputs = [e.destination for e in self._get_output_edges(node_id, COLLECTION_FIELD)]

        if new_input is not None:
            field = new_input_field or ITEM_FIELD
            if field == ITEM_FIELD:
                item_inputs.append(new_input)
            elif field == COLLECTION_FIELD:
                collection_inputs.append(new_input)

        if new_output is not None:
            outputs.append(new_output)

        return item_inputs, collection_inputs, outputs

    def _get_collector_port_types(
        self,
        item_inputs: list[EdgeConnection],
        collection_inputs: list[EdgeConnection],
        outputs: list[EdgeConnection],
    ) -> tuple[list[Any], list[Any], list[Any]]:
        item_input_field_types = [
            field_type
            for edge in item_inputs
            for field_type in self._get_effective_output_field_types(edge.node_id, edge.field)
        ]
        collection_input_field_types = [
            field_type
            for edge in collection_inputs
            for field_type in self._get_effective_output_field_types(edge.node_id, edge.field)
        ]
        output_field_types = [get_input_field_type(self.get_node(e.node_id), e.field) for e in outputs]
        return item_input_field_types, collection_input_field_types, output_field_types

    def _resolve_item_input_types(self, item_input_field_types: list[Any]) -> set[Any]:
        resolved: set[Any] = set()
        for input_field_type in item_input_field_types:
            branches = (
                [input_field_type] if get_origin(input_field_type) in (None, Literal) else get_args(input_field_type)
            )
            for branch in branches:
                if branch == NoneType:
                    continue
                # A Literal's arguments are values, not types: `Literal[256, 512]` sends ints.
                if get_origin(branch) is Literal:
                    resolved.update(type(value) for value in get_args(branch))
                else:
                    resolved.add(branch)
        return resolved

    def _resolve_collection_input_types(
        self,
        collection_inputs: list[EdgeConnection],
        visited_collectors: Optional[set[str]] = None,
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> set[Any]:
        """Resolves collection item types, sharing visits across unioned branch sources."""
        if collector_input_types_cache is None:
            collector_input_types_cache = {}
        if visited_collectors is None:
            visited_collectors = set()
        input_field_types: set[Any] = set()
        for input_conn in collection_inputs:
            source_node = self.get_node(input_conn.node_id)
            sources: Iterable[EdgeConnection] = (input_conn,)
            if isinstance(source_node, _ConditionalValue) and input_conn.field == "value":
                conditional_sources = self._get_effective_output_connections(input_conn.node_id, input_conn.field)
                if conditional_sources is None:
                    input_field_types.update(extract_collection_item_types(Any))
                    continue
                sources = conditional_sources

            for source in sources:
                branch_source_node = self.get_node(source.node_id)
                if isinstance(branch_source_node, CollectInvocation) and source.field == COLLECTION_FIELD:
                    if branch_source_node.id in collector_input_types_cache:
                        input_field_types.update(collector_input_types_cache[branch_source_node.id])
                    else:
                        input_field_types.update(
                            self._resolve_collector_input_types(
                                branch_source_node.id, visited_collectors, collector_input_types_cache
                            )
                        )
                else:
                    output_field_type = get_output_field_type(branch_source_node, source.field)
                    input_field_types.update(extract_collection_item_types(output_field_type))
        return input_field_types

    def _validate_collector_collection_inputs(self, collection_input_field_types: list[Any]) -> str | None:
        if not all((is_list_or_contains_list(t) or is_any(t) for t in collection_input_field_types)):
            return "Collector collection input must be a collection"
        return None

    def _get_collector_input_root_type_from_resolved_types(
        self, input_field_types: set[Any]
    ) -> tuple[bool, Any | None]:
        non_any_input_field_types = {t for t in input_field_types if t != Any}
        if non_any_input_field_types == {int, float}:
            return False, float

        root_types = self._get_type_tree_root_types(non_any_input_field_types)
        if len(root_types) > 1:
            return True, None
        return False, root_types[0] if len(root_types) == 1 else None

    def _validate_collector_output_types(
        self, output_field_types: list[Any], input_root_type: Any | None
    ) -> str | None:
        if not all(is_list_or_contains_list(t) or is_any(t) for t in output_field_types):
            return "Collector output must connect to a collection input"

        # Read item types from the list branch: the first type argument of `Union[list[X], X]` or
        # `Optional[list[X]]` is `list[X]` itself, not the item type.
        if input_root_type is not None:
            if not all(
                is_any(t)
                or any(
                    is_any(item_type) or _is_subtype(input_root_type, item_type)
                    for item_type in extract_collection_item_types(t)
                )
                for t in output_field_types
            ):
                return "Collector outputs must connect to a collection input with a matching type"
        elif any(not is_any(t) and Any not in extract_collection_item_types(t) for t in output_field_types):
            return "Collector outputs must connect to a collection input with a matching type"

        return None

    def _validate_downstream_collector_outputs(
        self,
        outputs: list[EdgeConnection],
        input_root_type: Any | None,
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> str | None:
        for output in outputs:
            output_node = self.get_node(output.node_id)
            if not isinstance(output_node, CollectInvocation) or output.field != COLLECTION_FIELD:
                continue
            output_root_type = self._get_collector_input_root_type(output_node.id, collector_input_types_cache)
            if output_root_type is None:
                continue
            if input_root_type is None:
                if output_root_type != Any:
                    return "Collector outputs must connect to a collection input with a matching type"
                continue
            if not are_connection_types_compatible(input_root_type, output_root_type):
                return "Collector outputs must connect to a collection input with a matching type"
        return None

    def _is_collector_connection_valid(
        self,
        node_id: str,
        new_input: Optional[EdgeConnection] = None,
        new_input_field: Optional[str] = None,
        new_output: Optional[EdgeConnection] = None,
        validate_downstream_outputs: bool = True,
        collector_input_types_cache: _CollectorInputTypesCache | None = None,
    ) -> str | None:
        item_inputs, collection_inputs, outputs = self._get_collector_connections(
            node_id, new_input=new_input, new_input_field=new_input_field, new_output=new_output
        )

        if len(item_inputs) == 0 and len(collection_inputs) == 0:
            return "Collector must have at least one item or collection input edge"

        item_input_field_types, collection_input_field_types, output_field_types = self._get_collector_port_types(
            item_inputs, collection_inputs, outputs
        )

        collection_input_error = self._validate_collector_collection_inputs(collection_input_field_types)
        if collection_input_error is not None:
            return collection_input_error

        input_field_types = self._resolve_item_input_types(item_input_field_types)
        input_field_types.update(
            self._resolve_collection_input_types(
                collection_inputs, collector_input_types_cache=collector_input_types_cache
            )
        )

        has_multiple_root_types, input_root_type = self._get_collector_input_root_type_from_resolved_types(
            input_field_types
        )
        if has_multiple_root_types:
            return "Collector input collection items must be of a single type"

        if new_input is None and collector_input_types_cache is not None:
            collector_input_types_cache[node_id] = set(input_field_types)

        output_type_error = self._validate_collector_output_types(output_field_types, input_root_type)
        if output_type_error is not None:
            return output_type_error

        if validate_downstream_outputs:
            downstream_output_error = self._validate_downstream_collector_outputs(
                outputs, input_root_type, collector_input_types_cache
            )
            if downstream_output_error is not None:
                return downstream_output_error

        return None

    def nx_graph(self) -> "nx.DiGraph":
        """Returns a NetworkX DiGraph representing the layout of this graph"""
        # TODO: Cache this?
        g = nx.DiGraph()
        g.add_nodes_from(list(self.nodes.keys()))
        edges = dict.fromkeys((e.source.node_id, e.destination.node_id) for e in self.edges if e.type == "default")
        g.add_edges_from(edges)
        return g

    def nx_graph_flat(self, nx_graph: Optional["nx.DiGraph"] = None) -> "nx.DiGraph":
        """Returns a flattened NetworkX DiGraph, including all subgraphs (but not with iterations expanded)"""
        g = nx_graph or nx.DiGraph()

        # Add all nodes from this graph except graph/iteration nodes
        g.add_nodes_from([n.id for n in self.nodes.values()])

        edges = dict.fromkeys((e.source.node_id, e.destination.node_id) for e in self.edges if e.type == "default")
        g.add_edges_from(edges)
        return g


def _edge_index_property(name: str) -> property:
    def getter(graph: Graph) -> Optional[dict[str, list[Edge]]]:
        return getattr(graph.__pydantic_private__["_edge_indexes"], name)

    def setter(graph: Graph, value: Optional[dict[str, list[Edge]]]) -> None:
        setattr(graph.__pydantic_private__["_edge_indexes"], name, value)

    return property(getter, setter)


Graph._input_edges_by_node = _edge_index_property("input_edges_by_node")
Graph._output_edges_by_node = _edge_index_property("output_edges_by_node")
