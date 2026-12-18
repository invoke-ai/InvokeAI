"""The MOSS-Image edit LoRA canvas graphs webv2 compiles are graphs this backend accepts.

`mossImageEditLoraCanvasGraphs.json` is written by webv2's `compileCanvasGraph.test.ts` (regenerate with `vitest -u`)
from the real canvas compiler: a txt2img and an inpaint submission with CFG, each with one control layer running a
MOSS-Image edit LoRA. Pydantic validates every node against its invocation and `Graph.validate_self` checks the edge
types from `moss_image_edit_lora` into `moss_image_denoise.edit_lora`. No model is loaded.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from invokeai.app.invocations.moss_image.moss_image_denoise import MossImageDenoiseInvocation
from invokeai.app.invocations.moss_image.moss_image_edit_lora import MossImageEditLoRAInvocation
from invokeai.app.services.shared.graph import Graph

FIXTURE_PATH = (
    Path(__file__).parents[3]
    / "invokeai"
    / "frontend"
    / "webv2"
    / "src"
    / "features"
    / "generation"
    / "core"
    / "__snapshots__"
    / "mossImageEditLoraCanvasGraphs.json"
)

GRAPHS: dict[str, Any] = {
    name: graph for name, graph in json.loads(FIXTURE_PATH.read_text(encoding="utf-8")).items() if name != "_comment"
}


@pytest.fixture(params=sorted(GRAPHS), ids=str)
def name(request: pytest.FixtureRequest) -> str:
    return request.param


def _graph(name: str) -> Graph:
    graph = Graph.model_validate(GRAPHS[name])
    graph.validate_self()
    return graph


def _only(graph: Graph, cls: type) -> Any:
    nodes = [node for node in graph.nodes.values() if isinstance(node, cls)]
    assert len(nodes) == 1
    return nodes[0]


def _inputs(graph: Graph, node_id: str) -> dict[str, Any]:
    """A node's edge-fed inputs, by destination field."""
    return {e.destination.field: e.source for e in graph.edges if e.destination.node_id == node_id}


def test_every_field_the_frontend_writes_is_one_the_invocation_declares(name: str) -> None:
    """Pydantic ignores an unknown key, so a misnamed field would validate and run at its default."""
    graph = Graph.model_validate(GRAPHS[name])
    for node_id, raw in GRAPHS[name]["nodes"].items():
        node = graph.nodes[node_id]
        if type(node).model_config.get("extra") == "allow":
            # `core_metadata` records whatever the graph gives it.
            continue
        unknown = set(raw) - set(type(node).model_fields)
        assert unknown == set(), f"{raw['type']} has no field(s) {sorted(unknown)}"


def test_the_edit_lora_reaches_the_denoise_with_its_reference_stretched_to_the_output_size(name: str) -> None:
    graph = _graph(name)
    denoise = _only(graph, MossImageDenoiseInvocation)
    edit = _only(graph, MossImageEditLoRAInvocation)

    assert (edit.lora.base.value, edit.lora.type.value) == ("moss-image", "lora")
    assert edit.weight == 0.9
    assert [image.image_name for image in edit.reference_images] == ["m-control.png"]
    # Reference and image rotary positions are centred, so a reference of another size leaves the edges uncontrolled.
    assert (edit.width, edit.height) == (denoise.width, denoise.height)
    source = _inputs(graph, denoise.id)["edit_lora"]
    assert (source.node_id, source.field) == (edit.id, "edit_lora")
    vae = _inputs(graph, edit.id)["vae"]
    assert graph.nodes[vae.node_id].get_type() == "moss_image_model_loader"


def test_every_prompt_the_denoise_reads_is_encoded_with_the_edit_lora_reference(name: str) -> None:
    """The denoise refuses a prompt encoded with another reference count than the edit LoRA's."""
    graph = _graph(name)
    denoise = _only(graph, MossImageDenoiseInvocation)
    edit = _only(graph, MossImageEditLoRAInvocation)
    inputs = _inputs(graph, denoise.id)

    encoders = [graph.nodes[inputs[field].node_id] for field in ("positive_conditioning", "negative_conditioning")]
    for encoder in encoders:
        assert encoder.get_type() == "moss_image_text_encoder"
        assert encoder.reference_images == edit.reference_images
