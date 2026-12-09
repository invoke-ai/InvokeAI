"""The images and videos a queue item delivers: one walk for the queue's stored references and its reads.

An item's deliverable results are the media its session's results name, once each, whose record exists and is not a
mask or control image: those that are not intermediate, or if it has none, the intermediate `general` media of nodes
nothing in its graph consumes. Canvas runs that stage onto the canvas save only intermediates, among them resized
copies of their inputs and masks, which feed later nodes; their staged result is the graph's output node.
"""

import itertools
import json
from collections.abc import Collection, Iterator, Mapping
from typing import Any, Literal, NamedTuple, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ResultKind = Literal["image", "video"]


class ResultRef(BaseModel):
    """An image or video a queue item's results name."""

    model_config = ConfigDict(frozen=True)

    kind: ResultKind = Field(description="Whether the result is an image or a video")
    name: str = Field(description="The image_name or video_name of the result")


class MediaRecord(NamedTuple):
    is_intermediate: bool
    category: str


def output_member(value: object, name: str) -> Any:
    """A member of a result, as a model's attribute or a stored document's key."""
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def media_ref(value: object) -> Optional[ResultRef]:
    """The image or video an image or video field names; None for anything else."""
    image_name = output_member(value, "image_name")
    if isinstance(image_name, str):
        return ResultRef(kind="image", name=image_name)
    video_name = output_member(value, "video_name")
    if isinstance(video_name, str):
        return ResultRef(kind="video", name=video_name)
    return None


def single_refs(output: object) -> list[ResultRef]:
    """The output's own image and video."""
    return [
        ref for ref in (media_ref(output_member(output, "image")), media_ref(output_member(output, "video"))) if ref
    ]


def _output_refs(output: object) -> Iterator[ResultRef]:
    yield from single_refs(output)
    collection = output_member(output, "collection")
    if isinstance(collection, list):
        yield from (ref for item in collection if (ref := media_ref(item)) is not None)


def produced_refs(state: Mapping[str, Any]) -> dict[ResultRef, bool]:
    """The media a stored session's results name, once each in result order, with whether a node nothing in the
    graph consumes produced it."""
    graph, results = state.get("graph"), state.get("results")
    if not isinstance(results, Mapping):
        return {}
    edges = graph.get("edges") if isinstance(graph, Mapping) else None
    consumed = {
        edge["source"].get("node_id")
        for edge in edges or []
        if isinstance(edge, Mapping) and isinstance(edge.get("source"), Mapping)
    }
    sources = state.get("prepared_source_mapping")
    sources = sources if isinstance(sources, Mapping) else {}
    produced: dict[ResultRef, bool] = {}
    for node_id, output in results.items():
        sink = sources.get(node_id, node_id) not in consumed
        for ref in _output_refs(output):
            produced[ref] = produced.get(ref, False) or sink
    return produced


def name_chunks(refs: Collection[ResultRef], size: int) -> Iterator[tuple[ResultKind, list[str]]]:
    """The refs' names by kind, sorted, in lists of at most `size` (`IN_CHUNK`): one `IN` list each, within SQLite's
    variable limit."""
    for kind in ("image", "video"):
        names = sorted({ref.name for ref in refs if ref.kind == kind})
        for chunk in itertools.batched(names, size):
            yield kind, list(chunk)


def deliverable_refs(produced: Mapping[ResultRef, bool], records: Mapping[ResultRef, MediaRecord]) -> list[ResultRef]:
    """The produced media an item delivers, given the records of those that exist (see the module's rule)."""
    usable = [
        (ref, sink, record)
        for ref, sink in produced.items()
        if (record := records.get(ref)) is not None and record.category not in ("mask", "control")
    ]
    final = [ref for ref, _, record in usable if not record.is_intermediate]
    return final or [ref for ref, sink, record in usable if sink and record.category == "general"]


def session_state(stored: Optional[str]) -> Mapping[str, Any]:
    """A stored session's state document, flat or in a `{version, state}` envelope; empty if it does not parse."""
    try:
        payload = json.loads(stored or "")
    except ValueError:
        return {}
    if not isinstance(payload, dict):
        return {}
    state = payload.get("state") if "version" in payload else payload
    return state if isinstance(state, dict) else {}


def result_refs_json(refs: list[ResultRef]) -> str:
    """Refs as `session_queue.result_refs` stores them."""
    return json.dumps([ref.model_dump() for ref in refs], separators=(",", ":"))


def parse_result_refs(stored: Optional[str]) -> Optional[list[ResultRef]]:
    """Stored result references; None when none are stored or they do not parse."""
    if stored is None:
        return None
    try:
        return [ResultRef.model_validate(ref) for ref in json.loads(stored)]
    except (TypeError, ValueError, ValidationError):
        return None
