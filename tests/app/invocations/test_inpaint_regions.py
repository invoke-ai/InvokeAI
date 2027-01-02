import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from PIL import Image

from invokeai.app.invocations.fields import BoundingBoxField, ImageField, InpaintRegionField, TensorField
from invokeai.app.invocations.image import ImageLerpInvocation
from invokeai.app.invocations.inpaint_regions import (
    CropInpaintRegionInvocation,
    InpaintRegionsInvocation,
    PasteInpaintRegionInvocation,
)
from invokeai.app.invocations.loops import ForInvocation, ForReturnInvocation, StateGetInvocation, StateSetInvocation
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.graph import Graph, GraphExecutionState
from tests.test_nodes import create_edge, create_loop_linkage


def _mask(width: int, height: int, box: tuple[int, int, int, int] | None) -> torch.Tensor:
    mask = torch.zeros((1, height, width), dtype=torch.bool)
    if box is not None:
        x_min, y_min, x_max, y_max = box
        mask[0, y_min:y_max, x_min:x_max] = True
    return mask


class _Store:
    """The images and tensors the nodes read and write."""

    def __init__(self, images: dict[str, Image.Image], tensors: dict[str, torch.Tensor], canceled: bool = False):
        self.pictures = dict(images)
        self.context = MagicMock()
        self.context.util.is_canceled.return_value = canceled
        self.context.tensors.load.side_effect = lambda name: tensors[name].clone()
        self.context.images.get_dto.side_effect = self._dto
        self.context.images.get_pil.side_effect = self._get_pil
        self.context.images.save.side_effect = self._save

    def _dto(self, name: str) -> SimpleNamespace:
        image = self.pictures[name]
        return SimpleNamespace(image_name=name, width=image.width, height=image.height)

    def _get_pil(self, name: str, mode: str | None = None) -> Image.Image:
        image = self.pictures[name]
        return image if mode is None else image.convert(mode)

    def _save(self, image: Image.Image, **_) -> SimpleNamespace:
        name = f"saved-{len(self.pictures)}"
        self.pictures[name] = image
        return self._dto(name)


def _regions(
    image_size: tuple[int, int],
    boxes: list[tuple[int, int, int, int] | None],
    render: tuple[int, int] = (1024, 1024),
    context: float = 2.0,
) -> list[InpaintRegionField]:
    tensors = {str(index): _mask(*image_size, box) for index, box in enumerate(boxes)}
    store = _Store({"image": Image.new("RGB", image_size)}, tensors)
    node = InpaintRegionsInvocation(
        id="regions",
        image=ImageField(image_name="image"),
        masks=[TensorField(tensor_name=name) for name in tensors],
        bounding_boxes=[
            BoundingBoxField(x_min=0, y_min=0, x_max=1, y_max=1, label=f"object-{index}") for index in tensors
        ],
        width=render[0],
        height=render[1],
        context=context,
    )
    return node.invoke(store.context).regions


def _rect(region: InpaintRegionField) -> tuple[int, int, int, int]:
    return (region.x, region.y, region.width, region.height)


@pytest.mark.parametrize(
    ("image_size", "box", "render", "expected"),
    [
        # Centred on the object, twice its side.
        ((2048, 2048), (900, 900, 1000, 1000), (1024, 1024), (850, 850, 200, 200)),
        # Shifted into the image at a corner and at an edge.
        ((2048, 2048), (0, 0, 100, 100), (1024, 1024), (0, 0, 200, 200)),
        ((2048, 2048), (1948, 900, 2048, 1000), (1024, 1024), (1848, 850, 200, 200)),
        # Larger than the image in one direction: the image sits in the middle of it.
        ((2000, 300), (900, 50, 1100, 250), (1024, 1024), (800, -50, 400, 400)),
        # The render size's aspect ratio, from the side that needs more room.
        ((2048, 2048), (900, 900, 1000, 1000), (1216, 832), (804, 850, 292, 200)),
        # Twice the object would have to shrink, so the cut-out stops at the render size.
        ((2048, 2048), (500, 500, 1300, 1300), (1024, 1024), (388, 388, 1024, 1024)),
    ],
)
def test_the_cut_out_surrounds_the_object_in_the_render_aspect(image_size, box, render, expected):
    (region,) = _regions(image_size, [box], render)

    assert _rect(region) == expected
    assert region.label == "object-0"
    assert region.mask.tensor_name == "0"


def test_empty_masks_and_objects_too_large_to_gain_are_left_out():
    whole_image = (0, 0, 1536, 1024)
    too_large = (100, 0, 1050, 300)
    kept = (100, 100, 200, 200)

    regions = _regions((1536, 1024), [None, whole_image, too_large, kept])

    assert [region.label for region in regions] == ["object-3"]
    assert _regions((1536, 1024), []) == []


def test_mask_and_box_counts_must_match():
    node = InpaintRegionsInvocation(
        id="regions", image=ImageField(image_name="i"), masks=[TensorField(tensor_name="0")]
    )

    with pytest.raises(ValueError, match="1 masks but 0 bounding boxes"):
        node.invoke(MagicMock())


def test_finding_regions_stops_when_canceled():
    store = _Store({"image": Image.new("RGB", (8, 8))}, {}, canceled=True)
    node = InpaintRegionsInvocation(
        id="regions",
        image=ImageField(image_name="image"),
        masks=[TensorField(tensor_name="0")],
        bounding_boxes=[BoundingBoxField(x_min=0, y_min=0, x_max=1, y_max=1)],
    )

    with pytest.raises(CanceledException):
        node.invoke(store.context)


def _noise(mode: str, size: tuple[int, int]) -> Image.Image:
    # Smooth, so that a round trip through another size can come back close to it.
    generator = np.random.default_rng(0)
    # Band by band: resizing an RGBA image as a whole weights its colours by alpha.
    bands = [
        Image.fromarray(generator.integers(0, 256, (6, 8), dtype=np.uint8)).resize(size, Image.Resampling.BICUBIC)
        for _ in mode
    ]
    return Image.merge(mode, bands)


def _crop_and_paste(mode: str, box: tuple[int, int, int, int], size=(400, 300), painted: Image.Image | None = None):
    source = _noise(mode, size)
    tensors = {"0": _mask(*size, box)}
    store = _Store({"image": source}, tensors)
    (region,) = (
        InpaintRegionsInvocation(
            id="regions",
            image=ImageField(image_name="image"),
            masks=[TensorField(tensor_name="0")],
            bounding_boxes=[BoundingBoxField(x_min=0, y_min=0, x_max=1, y_max=1, label="face")],
            width=512,
            height=512,
        )
        .invoke(store.context)
        .regions
    )
    crop = CropInpaintRegionInvocation(
        id="crop", image=ImageField(image_name="image"), region=region, width=512, height=512, edge=32
    ).invoke(store.context)
    painted_name = crop.image.image_name
    if painted is not None:
        store.pictures["painted"] = painted
        painted_name = "painted"
    output = PasteInpaintRegionInvocation(
        id="paste",
        image=ImageField(image_name="image"),
        painted=ImageField(image_name=painted_name),
        region=region,
        edge=32,
    ).invoke(store.context)
    return source, store, region, crop, store.pictures[output.image.image_name]


def test_the_cut_out_is_enlarged_and_its_mask_marks_the_object_and_its_edge():
    _, store, region, crop, _ = _crop_and_paste("RGB", (100, 100, 180, 180))

    cut_out, mask = store.pictures[crop.image.image_name], store.pictures[crop.mask.image_name]
    assert cut_out.size == mask.size == (512, 512)
    assert (crop.width, crop.height, crop.label) == (512, 512, "face")
    assert _rect(region) == (60, 60, 160, 160)
    # The object spans 128..384 at the render size; 32 px around it are redrawn too.
    row = np.asarray(mask)[256]
    assert np.flatnonzero(row == 0)[[0, -1]].tolist() == [96, 415]
    assert set(np.unique(row)) == {0, 255}


def test_a_cut_out_over_the_image_edge_repeats_the_edge_pixels():
    source = _noise("RGB", (400, 100))
    store = _Store({"image": source}, {"0": _mask(400, 100, (150, 10, 250, 90))})
    region = InpaintRegionField(mask=TensorField(tensor_name="0"), x=100, y=-50, width=200, height=200)

    crop = CropInpaintRegionInvocation(
        id="crop", image=ImageField(image_name="image"), region=region, width=200, height=200
    ).invoke(store.context)

    pixels = np.asarray(store.pictures[crop.image.image_name])
    expected = np.asarray(source)[:, 100:300]
    assert (pixels[:50] == expected[0]).all()
    assert (pixels[50:150] == expected).all()
    assert (pixels[150:] == expected[-1]).all()


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
@pytest.mark.parametrize("box", [(100, 100, 180, 180), (0, 0, 80, 80), (100, 0, 300, 300)])
def test_pasting_an_unchanged_cut_out_leaves_the_image_as_it_was(mode, box):
    source, _, _, _, result = _crop_and_paste(mode, box)

    assert (result.mode, result.size) == (mode, source.size)
    difference = np.abs(np.asarray(result, dtype=int) - np.asarray(source, dtype=int))
    assert difference.max() <= 3


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_only_the_object_and_the_fade_around_it_change(mode):
    source, _, _, _, result = _crop_and_paste(mode, (100, 100, 180, 180), painted=Image.new("RGB", (512, 512), "red"))

    before, after = np.asarray(source), np.asarray(result)
    assert (after[100:180, 100:180, :3] == (255, 0, 0)).all()
    # 32 px at the render size are 10 px of this 160 px cut-out.
    outside = np.ones(before.shape[:2], dtype=bool)
    outside[90:190, 90:190] = False
    assert (after[outside] == before[outside]).all()
    assert (after[140, 95, :3] != before[140, 95, :3]).any()
    assert (after[140, 95, :3] != (255, 0, 0)).any()
    if mode == "RGBA":
        assert (after[..., 3] == before[..., 3]).all()


def test_the_fade_ends_before_a_cut_out_side_inside_the_image():
    # Near the size limit the cut-out leaves 26 px around the object, less than the 32 px edge.
    source, _, region, _, result = _crop_and_paste(
        "RGB", (282, 282, 742, 742), size=(1024, 1024), painted=Image.new("RGB", (512, 512), "red")
    )

    assert _rect(region) == (256, 256, 512, 512)
    before, after = np.asarray(source), np.asarray(result)
    assert (after[282:742, 282:742] == (255, 0, 0)).all()
    for side in (np.s_[256, 256:768], np.s_[767, 256:768], np.s_[256:768, 256], np.s_[256:768, 767]):
        assert (after[side] == before[side]).all()
    assert (after[512, 272] != before[512, 272]).any()


@pytest.mark.parametrize("node_type", [CropInpaintRegionInvocation, PasteInpaintRegionInvocation])
def test_a_mask_of_another_size_than_the_image_is_rejected(node_type):
    store = _Store({"image": Image.new("RGB", (64, 64))}, {"0": _mask(32, 32, (0, 0, 8, 8))})
    region = InpaintRegionField(mask=TensorField(tensor_name="0"), x=0, y=0, width=16, height=16)
    extra = {"painted": ImageField(image_name="image")} if node_type is PasteInpaintRegionInvocation else {}
    node = node_type(id="node", image=ImageField(image_name="image"), region=region, **extra)

    with pytest.raises(ValueError, match="to match the image"):
        node.invoke(store.context)


@pytest.mark.parametrize("count", [0, 1, 3])
def test_a_for_loop_pastes_one_region_after_another_across_session_reloads(count):
    size = (600, 200)
    boxes = [(50 + 200 * index, 60, 110 + 200 * index, 120) for index in range(count)]
    tensors = {str(index): _mask(*size, box) for index, box in enumerate(boxes)}
    store = _Store({"image": Image.new("RGB", size)}, tensors)
    image = ImageField(image_name="image")

    graph = Graph()
    for node in (
        InpaintRegionsInvocation(
            id="regions",
            image=image,
            masks=[TensorField(tensor_name=name) for name in tensors],
            bounding_boxes=[BoundingBoxField(x_min=0, y_min=0, x_max=1, y_max=1, label="face") for _ in boxes],
        ),
        StateSetInvocation(id="start", key="image", value=image),
        ForInvocation(id="for"),
        StateGetInvocation(id="current", key="image"),
        CropInpaintRegionInvocation(id="crop", width=512, height=512),
        # Stands in for the redraw: turns the cut-out white.
        ImageLerpInvocation(id="paint", min=255, max=255),
        PasteInpaintRegionInvocation(id="paste"),
        StateSetInvocation(id="next", key="image"),
        ForReturnInvocation(id="return"),
        StateGetInvocation(id="end", key="image"),
    ):
        graph.add_node(node)
    for source, source_field, destination, destination_field in (
        ("regions", "regions", "for", "collection"),
        ("start", "state", "for", "state"),
        ("for", "state", "current", "state"),
        ("current", "value", "crop", "image"),
        ("for", "item", "crop", "region"),
        ("current", "value", "paste", "image"),
        ("for", "item", "paste", "region"),
        ("crop", "image", "paint", "image"),
        ("paint", "image", "paste", "painted"),
        ("for", "state", "next", "state"),
        ("paste", "image", "next", "value"),
        ("next", "state", "return", "state"),
        ("for", "final_state", "end", "state"),
    ):
        graph.add_edge(create_edge(source, source_field, destination, destination_field))
    graph.add_edge(create_loop_linkage("for", "return"))

    state = GraphExecutionState(graph=graph)
    final = None
    pasted = 0
    while (node := state.next()) is not None:
        output = node.invoke(store.context)
        state.complete(node.id, output)
        pasted += isinstance(node, PasteInpaintRegionInvocation)
        if state.prepared_source_mapping[node.id] == "end":
            final = output.value
        state = GraphExecutionState.model_validate_json(state.model_dump_json(warnings=False, exclude_none=True))

    assert state.is_complete() and not state.has_error()
    assert pasted == count
    result = np.asarray(store.pictures[ImageField.model_validate(final).image_name])
    assert [tuple(result[90, 80 + 200 * index]) for index in range(count)] == [(255, 255, 255)] * count


def test_a_region_survives_json():
    region = InpaintRegionField(mask=TensorField(tensor_name="t"), label="hand", x=-4, y=2, width=10, height=12)

    assert InpaintRegionField.model_validate(json.loads(region.model_dump_json())) == region
