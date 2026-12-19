"""Router for pushing layers, a bounding box and a destination board into a user's canvas.

The canvas counterpart of `video_recall.py`. The request is validated and resolved here, then delivered to one
editor tab of the caller as a `canvas_recall_requested` event; that tab applies it through its own canvas commands
(so undo and autosave behave as for a user edit) and reports back, which this endpoint waits for.
"""

import asyncio
import io
import json
import math
import traceback
import uuid
from typing import Annotated, Any, Literal, NamedTuple, Optional, Self

import numpy as np
from fastapi import Body, HTTPException, Path, Query, Request, UploadFile
from fastapi.routing import APIRouter
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from invokeai.app.api.auth_dependencies import CurrentUserOrDefault
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.routers._access import assert_board_write_access, assert_image_read_access, assert_project_owned
from invokeai.app.api.routers.image_move_maintenance import assert_image_move_maintenance_inactive
from invokeai.app.api.sockets import (
    CANVAS_RECALL_LAYER_ID_MAX_LENGTH,
    CanvasRecallStatus,
    SocketIO,
    TooManyPendingCanvasRecallsError,
)
from invokeai.app.services.events.events_common import (
    CanvasRecallBbox,
    CanvasRecallControlLayer,
    CanvasRecallInpaintMask,
    CanvasRecallLayerUpdate,
    CanvasRecallMode,
    CanvasRecallRasterLayer,
    CanvasRecallRegionalGuidance,
    CanvasRecallRequestedEvent,
)
from invokeai.app.services.image_files.image_files_common import ImageFileNotFoundException
from invokeai.app.services.image_records.image_records_common import (
    ImageCategory,
    ImageRecordNotFoundException,
    ResourceOrigin,
)
from invokeai.app.services.model_records.model_records_base import UnknownModelException
from invokeai.backend.model_manager.taxonomy import ModelType

canvas_recall_router = APIRouter(prefix="/v1/recall/canvas", tags=["recall"])

MAX_LAYERS_PER_KIND = 32
MAX_REMOVED_LAYERS = 256
MAX_UPDATED_LAYERS = 256
MAX_CANVAS_DIMENSION = 16384
MAX_CANVAS_COORDINATE = 100_000
MAX_LAYER_SCALE = 16.0
MAX_PROMPT_LENGTH = 10_000
MAX_RECALL_TIMEOUT_SECONDS = 120.0
# The widest weight any control kind stores; the editor checks the model's own kind.
MIN_CONTROL_WEIGHT = -1.0
MAX_CONTROL_WEIGHT = 2.0
MAX_FILTER_TYPE_LENGTH = 64
MAX_FILTER_JSON_LENGTH = 4096
# Model types a control layer can use. The editor derives the control kind and checks it against the main model.
CONTROL_MODEL_TYPES = frozenset({ModelType.ControlNet, ModelType.T2IAdapter, ModelType.ControlLoRa, ModelType.LoRA})

_SIXTEEN_BIT_GRAYSCALE_MODES = frozenset({"I", "I;16", "I;16B", "I;16L", "I;16N"})

# `failed` reasons given only before the editor changes the canvas (`editor_outdated` by the server, before sending).
# Any other failure, `error` included, may follow committed layers that reference the recall's converted masks.
NOTHING_COMMITTED_FAILURE_REASONS = frozenset(
    {
        "invalid_payload",
        "account_changed",
        "no_active_project",
        "project_mismatch",
        "editing_locked",
        "stale_document",
        "layers_locked",
        "editor_busy",
        "canvas_unavailable",
        "editor_outdated",
        "control_model_unsuitable",
        "invalid_control_settings",
        "invalid_filter",
        "filter_failed",
        "layer_type_mismatch",
    }
)

MediaName = Annotated[str, StringConstraints(min_length=1, max_length=255)]
LayerName = Annotated[str, StringConstraints(max_length=255)]
LayerId = Annotated[str, StringConstraints(min_length=1, max_length=CANVAS_RECALL_LAYER_ID_MAX_LENGTH)]
Prompt = Annotated[str, StringConstraints(max_length=MAX_PROMPT_LENGTH)]
Coordinate = Annotated[int, Field(ge=-MAX_CANVAS_COORDINATE, le=MAX_CANVAS_COORDINATE)]
Dimension = Annotated[int, Field(gt=0, le=MAX_CANVAS_DIMENSION)]
MaskMode = Literal["auto", "luminance", "alpha"]

_MASK_MODE_DESCRIPTION = (
    "How the mask image marks masked pixels. `alpha`: opaque pixels are masked. `luminance`: white pixels are"
    " masked, black ones are not. `auto` (default): `alpha` when the image has transparency, else `luminance`."
)


class CanvasRecallBboxParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: Coordinate = Field(description="Left edge of the bounding box, in canvas pixels")
    y: Coordinate = Field(description="Top edge of the bounding box, in canvas pixels")
    width: Dimension = Field(description="Width of the bounding box")
    height: Dimension = Field(description="Height of the bounding box")


class _CanvasRecallImageLayerParameter(BaseModel):
    # A gallery image placed on the canvas as a layer: the fields raster and control layers share.
    model_config = ConfigDict(extra="forbid")

    image_name: MediaName = Field(description="The name of a gallery image")
    x: Coordinate = Field(default=0, description="Canvas x of the layer's top-left corner")
    y: Coordinate = Field(default=0, description="Canvas y of the layer's top-left corner")
    width: Optional[Dimension] = Field(
        default=None, description="Display width; alone, it scales the image keeping its aspect ratio"
    )
    height: Optional[Dimension] = Field(
        default=None, description="Display height; alone, it scales the image keeping its aspect ratio"
    )
    scale: Optional[float] = Field(
        default=None, gt=0, le=MAX_LAYER_SCALE, description="Uniform scale factor; excludes width and height"
    )
    name: Optional[LayerName] = Field(default=None, description="The layer's name")

    @model_validator(mode="after")
    def _scale_excludes_size(self) -> Self:
        if self.scale is not None and (self.width is not None or self.height is not None):
            raise ValueError("give either scale or width/height, not both")
        return self


class CanvasRecallRasterLayerParameter(_CanvasRecallImageLayerParameter):
    pass


def _is_filter_value(value: Any, nested: bool = False) -> bool:
    """A JSON scalar, or (one level deep, e.g. a model identifier) an object of them."""
    if value is None or isinstance(value, (bool, int, str)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict) and not nested:
        return all(_is_filter_value(item, nested=True) for item in value.values())
    return False


class CanvasRecallControlLayerParameter(_CanvasRecallImageLayerParameter):
    model_key: Optional[MediaName] = Field(
        default=None, description="The control model's key; give either this or `model_name`"
    )
    model_name: Optional[MediaName] = Field(
        default=None,
        description="The control model's name; give either this or `model_key`. Must name exactly one control model",
    )
    weight: Optional[float] = Field(
        default=None,
        ge=MIN_CONTROL_WEIGHT,
        le=MAX_CONTROL_WEIGHT,
        allow_inf_nan=False,
        description="The control weight; omitted takes the default of the model's control kind",
    )
    begin_step_percent: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Where control begins, 0-1; omitted takes the default of the model's control kind",
    )
    end_step_percent: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Where control ends, 0-1; omitted takes the default of the model's control kind",
    )
    filter: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "A filter the editor runs on the image, which then stays the layer's original: `type` names the filter,"
            " other keys override its settings. Omitted or null uses the image as the control map as it is"
        ),
        examples=[{"type": "depth_anything_depth_estimation", "model_size": "small_v2"}],
    )

    @field_validator("filter")
    @classmethod
    def _bounded_filter(cls, value: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if value is None:
            return None
        filter_type = value.get("type")
        if not isinstance(filter_type, str) or not filter_type or len(filter_type) > MAX_FILTER_TYPE_LENGTH:
            raise ValueError(
                f"filter needs a `type`: a non-empty string of at most {MAX_FILTER_TYPE_LENGTH} characters"
            )
        if not all(_is_filter_value(setting) for setting in value.values()):
            raise ValueError("filter settings must be JSON scalars, or objects of them")
        if len(json.dumps(value)) > MAX_FILTER_JSON_LENGTH:
            raise ValueError(f"filter must serialize to at most {MAX_FILTER_JSON_LENGTH} characters of JSON")
        return value

    @model_validator(mode="after")
    def _one_model_and_ordered_steps(self) -> Self:
        if (self.model_key is None) == (self.model_name is None):
            raise ValueError("give exactly one of model_key and model_name")
        if (
            self.begin_step_percent is not None
            and self.end_step_percent is not None
            and self.begin_step_percent >= self.end_step_percent
        ):
            raise ValueError("begin_step_percent must be less than end_step_percent")
        return self


class CanvasRecallRegionalGuidanceParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mask_image_name: MediaName = Field(description="The name of the mask image, e.g. from the mask upload endpoint")
    x: Coordinate = Field(default=0, description="Canvas x of the mask's top-left corner")
    y: Coordinate = Field(default=0, description="Canvas y of the mask's top-left corner")
    mask_mode: MaskMode = Field(default="auto", description=_MASK_MODE_DESCRIPTION)
    positive_prompt: Optional[Prompt] = Field(default=None, description="The region's positive prompt")
    negative_prompt: Optional[Prompt] = Field(default=None, description="The region's negative prompt")
    fill_color: Optional[str] = Field(
        default=None,
        pattern=r"^#[0-9a-fA-F]{6}$",
        description="The region's mask color as `#RRGGBB`; omitted takes the editor's next mask color",
        examples=["#e6194b"],
    )
    name: Optional[LayerName] = Field(default=None, description="The layer's name")

    @field_validator("fill_color")
    @classmethod
    def _lowercase_fill_color(cls, value: Optional[str]) -> Optional[str]:
        return value.lower() if value is not None else None


class CanvasRecallInpaintMaskParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mask_image_name: MediaName = Field(description="The name of the mask image, e.g. from the mask upload endpoint")
    x: Coordinate = Field(default=0, description="Canvas x of the mask's top-left corner")
    y: Coordinate = Field(default=0, description="Canvas y of the mask's top-left corner")
    mask_mode: MaskMode = Field(default="auto", description=_MASK_MODE_DESCRIPTION)
    name: Optional[LayerName] = Field(default=None, description="The layer's name")


_UPDATE_FIELDS = ("is_hidden", "is_enabled", "positive_prompt", "negative_prompt", "fill_color")


class CanvasRecallLayerUpdateParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: LayerId = Field(description="The canvas id of the layer to change, e.g. one of an earlier recall's `layer_ids`")
    is_hidden: Optional[bool] = Field(
        default=None,
        description=(
            "Hide or show the layer. Display only: a hidden layer still takes part in generation. Raster layers"
            " cannot be hidden; use `is_enabled`"
        ),
    )
    is_enabled: Optional[bool] = Field(
        default=None, description="Enable or disable the layer; a disabled layer takes no part in generation"
    )
    positive_prompt: Optional[Prompt] = Field(
        default=None, description="Regional guidance only: the new positive prompt; an empty string clears it"
    )
    negative_prompt: Optional[Prompt] = Field(
        default=None, description="Regional guidance only: the new negative prompt; an empty string clears it"
    )
    fill_color: Optional[str] = Field(
        default=None,
        pattern=r"^#[0-9a-fA-F]{6}$",
        description="Regional guidance only: the new mask color as `#RRGGBB`",
        examples=["#3cb44b"],
    )

    @field_validator("fill_color")
    @classmethod
    def _lowercase_fill_color(cls, value: Optional[str]) -> Optional[str]:
        return value.lower() if value is not None else None

    @model_validator(mode="after")
    def _changes_something(self) -> Self:
        if all(getattr(self, field) is None for field in _UPDATE_FIELDS):
            raise ValueError("an update needs at least one field to change besides id")
        return self


class CanvasRecallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: Optional[MediaName] = Field(
        default=None, description="Apply only if this is the editor's active project; one of the caller's projects"
    )
    layout_edit: bool = Field(default=True, description="Switch the editor to the Edit layout")
    board_id: Optional[MediaName] = Field(
        default=None,
        description="Select this gallery board and make it the generation destination; `none` is Uncategorized",
    )
    mode: CanvasRecallMode = Field(
        default="append",
        description="`append` adds to the canvas; `replace` clears it first, leaving an undo point to restore it",
    )
    bbox: Optional[CanvasRecallBboxParameter] = Field(default=None, description="The bounding box to set")
    fit_viewport: bool = Field(default=False, description="Fit the viewport to the canvas after applying")
    raster_layers: list[CanvasRecallRasterLayerParameter] = Field(
        default_factory=list, max_length=MAX_LAYERS_PER_KIND, description="Raster layers to add, bottom to top"
    )
    regional_guidance: list[CanvasRecallRegionalGuidanceParameter] = Field(
        default_factory=list, max_length=MAX_LAYERS_PER_KIND, description="Regional guidance layers to add"
    )
    inpaint_masks: list[CanvasRecallInpaintMaskParameter] = Field(
        default_factory=list, max_length=MAX_LAYERS_PER_KIND, description="Inpaint masks to add"
    )
    control_layers: list[CanvasRecallControlLayerParameter] = Field(
        default_factory=list,
        max_length=MAX_LAYERS_PER_KIND,
        description=(
            "Control layers to add, bottom to top. The editor checks each model against the project's main model"
            " and runs any filter before it changes the canvas"
        ),
    )
    remove_layer_ids: list[LayerId] = Field(
        default_factory=list,
        max_length=MAX_REMOVED_LAYERS,
        description=(
            "Canvas layer ids to remove, e.g. `layer_ids` of an earlier recall; `append` only. They go in the same"
            " undo step as the added layers. Ids not on the canvas are skipped; a locked one fails the recall"
        ),
    )
    update_layers: list[CanvasRecallLayerUpdateParameter] = Field(
        default_factory=list,
        max_length=MAX_UPDATED_LAYERS,
        description=(
            "Changes to layers already on the canvas; `append` only. Only the fields given change, in the same undo"
            " step as the added and removed layers. Ids not on the canvas are skipped and listed in `layers_missing`"
        ),
    )

    @model_validator(mode="after")
    def _removal_needs_append(self) -> "CanvasRecallRequest":
        if self.remove_layer_ids and self.mode != "append":
            raise ValueError("remove_layer_ids needs mode `append`; `replace` already clears the canvas")
        if self.update_layers and self.mode != "append":
            raise ValueError("update_layers needs mode `append`; `replace` leaves no layer to update")
        updated_ids = [update.id for update in self.update_layers]
        if len(set(updated_ids)) != len(updated_ids):
            raise ValueError("update_layers names a layer more than once; merge its changes into one entry")
        if not set(updated_ids).isdisjoint(self.remove_layer_ids):
            raise ValueError("a layer cannot be both in update_layers and in remove_layer_ids")
        return self


class CanvasRecallResponse(BaseModel):
    status: CanvasRecallStatus = Field(
        description=(
            "`applied` or `failed`: the editor tab's report. `unconfirmed`: the tab did not report in time, or"
            " closed. `no_editor`: the caller has no open editor tab, so nothing was sent"
        )
    )
    request_id: str = Field(description="The recall's id, as sent to the editor tab")
    queue_id: str = Field(description="The queue id the recall was made on")
    reason: Optional[str] = Field(default=None, description="Why the recall failed or is unconfirmed, a short code")
    layers_added: Optional[int] = Field(default=None, description="How many layers the tab added, as it reported")
    layer_ids: list[str] = Field(
        default_factory=list,
        description=(
            "When `applied`: the canvas ids of the added layers, in request order (raster layers, regional guidance,"
            " inpaint masks, control layers). Empty otherwise"
        ),
    )
    layers_removed: int = Field(
        default=0, description="When `applied`: how many of `remove_layer_ids` were on the canvas and removed"
    )
    layers_updated: int = Field(
        default=0,
        description="When `applied`: how many of `update_layers` were on the canvas and now hold their changes",
    )
    layers_missing: list[str] = Field(
        default_factory=list,
        description="When `applied`: the `update_layers` ids that were not on the canvas, in request order. Empty otherwise",
    )


class CanvasRecallMaskUploadResponse(BaseModel):
    image_name: str = Field(description="The stored mask's image name, to reference as `mask_image_name`")
    width: int = Field(description="The mask's width in pixels")
    height: int = Field(description="The mask's height in pixels")


def _image_dimensions(image_name: str, current_user: CurrentUserOrDefault) -> tuple[int, int]:
    if not ApiDependencies.invoker.services.image_records.exists(image_name):
        raise HTTPException(status_code=404, detail=f"Image not found: {image_name}")
    assert_image_read_access(image_name, current_user)
    try:
        record = ApiDependencies.invoker.services.image_records.get(image_name)
    except ImageRecordNotFoundException:
        raise HTTPException(status_code=404, detail=f"Image not found: {image_name}")
    # The record alone is not enough: the tab would only find the pixels missing after applying the recall, and a
    # `replace` has cleared the canvas by then. A thumbnail does not count.
    image_files = ApiDependencies.invoker.services.image_files
    if not image_files.validate_path(image_files.get_path(image_name, image_subfolder=record.image_subfolder)):
        raise HTTPException(status_code=404, detail=f"Image file not found: {image_name}")
    return record.width, record.height


def _layer_scale(layer: _CanvasRecallImageLayerParameter, width: int, height: int) -> tuple[float, float]:
    if layer.scale is not None:
        return layer.scale, layer.scale
    if layer.width is not None and layer.height is not None:
        return layer.width / width, layer.height / height
    if layer.width is not None:
        return layer.width / width, layer.width / width
    if layer.height is not None:
        return layer.height / height, layer.height / height
    return 1.0, 1.0


def _is_alpha_mask(image: Image.Image) -> bool:
    """Whether the image marks its mask with transparency: it has an alpha channel that is not fully opaque."""
    if "A" not in image.getbands() and "transparency" not in image.info:
        return False
    min_alpha, _ = image.convert("RGBA").getchannel("A").getextrema()
    return min_alpha < 255


def _sixteen_bit_to_eight_bit(image: Image.Image) -> Image.Image:
    """An `L` image of 16-bit greyscale samples scaled to 0-255. Pillow's own conversions clip them instead."""
    samples = np.clip(np.asarray(image, dtype=np.int64), 0, 65535)
    return Image.fromarray(((samples + 128) // 257).astype(np.uint8))


def _materialize_transparency(image: Image.Image) -> Image.Image:
    """Turn transparency Pillow keeps in `info` (a palette entry or a transparent colour) into an alpha channel."""
    transparency = image.info["transparency"]
    if image.mode in _SIXTEEN_BIT_GRAYSCALE_MODES and isinstance(transparency, int):
        # Pillow matches a 16-bit transparent value against clipped samples: compare the raw ones.
        alpha = np.where(np.asarray(image) == transparency, 0, 255).astype(np.uint8)
        return Image.merge("LA", (_sixteen_bit_to_eight_bit(image), Image.fromarray(alpha)))
    return image.convert("RGBA")


def _luminance_to_alpha(image: Image.Image) -> Image.Image:
    """White pixels become opaque (masked), black ones transparent. Transparent input pixels count as black."""
    if image.mode in _SIXTEEN_BIT_GRAYSCALE_MODES:
        image = _sixteen_bit_to_eight_bit(image)
    rgba = image.convert("RGBA")
    luminance = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba).convert("L")
    white = Image.new("L", rgba.size, 255)
    return Image.merge("RGBA", (white, white, white, luminance))


def _normalize_mask(
    image_name: str, size: tuple[int, int], mask_mode: MaskMode, current_user: CurrentUserOrDefault
) -> tuple[str, int, int]:
    """The name and size of an image whose alpha channel is the mask, as the canvas reads masks.

    The image itself when it already is one (or `alpha` is asked for); otherwise a new canvas asset derived from it.
    """
    width, height = size
    if mask_mode == "alpha":
        return image_name, width, height
    images = ApiDependencies.invoker.services.images
    try:
        image = images.get_pil_image(image_name)
    except ImageFileNotFoundException:
        raise HTTPException(status_code=404, detail=f"Image file not found: {image_name}")
    if mask_mode == "auto" and _is_alpha_mask(image):
        return image_name, width, height
    try:
        mask = images.create(
            image=_luminance_to_alpha(image),
            image_origin=ResourceOrigin.INTERNAL,
            image_category=ImageCategory.OTHER,
            is_intermediate=False,
            user_id=current_user.user_id,
        )
    except Exception:
        ApiDependencies.invoker.services.logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Failed to convert mask image: {image_name}")
    return mask.image_name, mask.width, mask.height


def _control_model_key(layer: CanvasRecallControlLayerParameter) -> str:
    """The key of the one control model the layer names, by key or by name."""
    store = ApiDependencies.invoker.services.model_manager.store
    if layer.model_key is not None:
        try:
            model = store.get_model(layer.model_key)
        except UnknownModelException:
            raise HTTPException(status_code=422, detail=f"Model not found: {layer.model_key}")
        if model.type not in CONTROL_MODEL_TYPES:
            raise HTTPException(
                status_code=422, detail=f"Model {layer.model_key} is a {model.type.value} model, not a control model"
            )
        return model.key
    matches = [
        model for model in store.search_by_attr(model_name=layer.model_name) if model.type in CONTROL_MODEL_TYPES
    ]
    if not matches:
        raise HTTPException(status_code=422, detail=f"No control model is named {layer.model_name}")
    if len(matches) > 1:
        raise HTTPException(
            status_code=422,
            detail=f"{len(matches)} control models are named {layer.model_name}; give its model_key instead",
        )
    return matches[0].key


class _ValidatedRecall(NamedTuple):
    # Each image's native size, by name.
    sizes: dict[str, tuple[int, int]]
    # The resolved model key of each control layer, in request order.
    control_model_keys: list[str]


def _validate_request(request: CanvasRecallRequest, current_user: CurrentUserOrDefault) -> _ValidatedRecall:
    """Check everything the recall touches before anything is created or sent."""
    assert_image_move_maintenance_inactive()
    assert_project_owned(request.project_id, current_user)
    if request.board_id is not None and request.board_id != "none":
        assert_board_write_access(request.board_id, current_user)
    names = [layer.image_name for layer in [*request.raster_layers, *request.control_layers]]
    names += [mask.mask_image_name for mask in [*request.regional_guidance, *request.inpaint_masks]]
    sizes = {name: _image_dimensions(name, current_user) for name in dict.fromkeys(names)}
    return _ValidatedRecall(sizes, [_control_model_key(layer) for layer in request.control_layers])


def _discard_images(image_names: list[str]) -> None:
    """Delete masks converted for a recall that did not use them. Best effort: a failure only leaves an asset."""
    for image_name in image_names:
        try:
            ApiDependencies.invoker.services.images.delete(image_name)
        except Exception:
            ApiDependencies.invoker.services.logger.error(
                f"Failed to delete unused canvas recall mask {image_name}:\n{traceback.format_exc()}"
            )


# Cleanups of conversions whose handler was cancelled. The event loop holds tasks only weakly.
_abandoned_conversions: set[asyncio.Task[None]] = set()


async def _discard_abandoned_conversion(
    socket_io: SocketIO, request_id: str, conversion: "asyncio.Future[CanvasRecallRequestedEvent]", created: list[str]
) -> None:
    """Once a conversion whose recall was cancelled before delivery settles, delete every mask it stored and only
    then release its reservation, so the per-user cap bounds conversions that are still running."""
    try:
        await asyncio.wait({conversion})
        if not conversion.cancelled():
            conversion.exception()  # Retrieved here: nobody else awaits it.
        await asyncio.to_thread(_discard_images, created)
    finally:
        socket_io.release_canvas_recall(request_id)


def _build_event(
    request: CanvasRecallRequest,
    queue_id: str,
    request_id: str,
    validated: _ValidatedRecall,
    current_user: CurrentUserOrDefault,
    created: list[str],
) -> CanvasRecallRequestedEvent:
    """Resolve the recall into its event. Names of the masks it converts are appended to `created` as they are
    stored, so the caller can discard them even when a later layer fails."""
    sizes = validated.sizes
    raster_layers = []
    for layer in request.raster_layers:
        width, height = sizes[layer.image_name]
        scale_x, scale_y = _layer_scale(layer, width, height)
        raster_layers.append(
            CanvasRecallRasterLayer(
                image_name=layer.image_name,
                width=width,
                height=height,
                x=layer.x,
                y=layer.y,
                scale_x=scale_x,
                scale_y=scale_y,
                name=layer.name,
            )
        )

    # A request naming the same mask twice in the same mode gets one converted image.
    normalized: dict[tuple[str, MaskMode], tuple[str, int, int]] = {}

    def normalize(image_name: str, mask_mode: MaskMode) -> tuple[str, int, int]:
        key = (image_name, mask_mode)
        if key not in normalized:
            normalized[key] = _normalize_mask(image_name, sizes[image_name], mask_mode, current_user)
            if normalized[key][0] != image_name:
                created.append(normalized[key][0])
        return normalized[key]

    regional_guidance = []
    for region in request.regional_guidance:
        image_name, width, height = normalize(region.mask_image_name, region.mask_mode)
        regional_guidance.append(
            CanvasRecallRegionalGuidance(
                image_name=image_name,
                width=width,
                height=height,
                x=region.x,
                y=region.y,
                positive_prompt=region.positive_prompt,
                negative_prompt=region.negative_prompt,
                fill_color=region.fill_color,
                name=region.name,
            )
        )
    inpaint_masks = []
    for inpaint_mask in request.inpaint_masks:
        image_name, width, height = normalize(inpaint_mask.mask_image_name, inpaint_mask.mask_mode)
        inpaint_masks.append(
            CanvasRecallInpaintMask(
                image_name=image_name,
                width=width,
                height=height,
                x=inpaint_mask.x,
                y=inpaint_mask.y,
                name=inpaint_mask.name,
            )
        )
    control_layers = []
    for layer, model_key in zip(request.control_layers, validated.control_model_keys, strict=True):
        width, height = sizes[layer.image_name]
        scale_x, scale_y = _layer_scale(layer, width, height)
        control_layers.append(
            CanvasRecallControlLayer(
                image_name=layer.image_name,
                width=width,
                height=height,
                x=layer.x,
                y=layer.y,
                scale_x=scale_x,
                scale_y=scale_y,
                name=layer.name,
                model_key=model_key,
                weight=layer.weight,
                begin_step_percent=layer.begin_step_percent,
                end_step_percent=layer.end_step_percent,
                filter=layer.filter,
            )
        )
    update_layers = [CanvasRecallLayerUpdate(**update.model_dump()) for update in request.update_layers]

    return CanvasRecallRequestedEvent.build(
        queue_id=queue_id,
        user_id=current_user.user_id,
        request_id=request_id,
        project_id=request.project_id,
        layout_edit=request.layout_edit,
        board_id=request.board_id,
        mode=request.mode,
        bbox=CanvasRecallBbox(**request.bbox.model_dump()) if request.bbox is not None else None,
        fit_viewport=request.fit_viewport,
        raster_layers=raster_layers,
        regional_guidance=regional_guidance,
        inpaint_masks=inpaint_masks,
        control_layers=control_layers,
        # Each id is removed once, so the tab's count stays within the deduplicated list.
        remove_layer_ids=list(dict.fromkeys(request.remove_layer_ids)),
        update_layers=update_layers,
    )


@canvas_recall_router.post(
    "/{queue_id}",
    operation_id="recall_canvas",
    response_model=CanvasRecallResponse,
    responses={
        403: {"description": "The caller may not read an image, or write to the board"},
        404: {"description": "An image, the board or the project does not exist"},
        409: {"description": "Image storage maintenance is active"},
        429: {"description": "The caller already has too many canvas recalls awaiting their editor's report"},
    },
)
async def recall_canvas(
    current_user: CurrentUserOrDefault,
    request: Request,
    queue_id: str = Path(..., description="The queue id to perform this operation on"),
    recall: CanvasRecallRequest = Body(..., description="What to do to the canvas"),
    timeout_seconds: float = Query(
        default=30.0,
        gt=0,
        le=MAX_RECALL_TIMEOUT_SECONDS,
        description="How long to wait for the editor tab's report before answering `unconfirmed`",
    ),
) -> CanvasRecallResponse:
    """Apply layers, a bounding box and a board to the current user's canvas, and wait for the outcome.

    Goes to one editor tab: the most recently focused one, else the most recently opened. That tab applies the
    recall as ordinary canvas edits, so undo and autosave treat it like the user's own, and reports whether it
    applied. Masks are converted to alpha masks first when their `mask_mode` asks for it.
    """
    socket_io: SocketIO = request.app.state.socket_io
    validated = await asyncio.to_thread(_validate_request, recall, current_user)
    # Checked before converting masks, so a caller without an editor leaves nothing behind.
    if socket_io.editor_target_sid(current_user.user_id) is None:
        return CanvasRecallResponse(status="no_editor", request_id=str(uuid.uuid4()), queue_id=queue_id)
    try:
        request_id = socket_io.reserve_canvas_recall(current_user.user_id)
    except TooManyPendingCanvasRecallsError:
        raise HTTPException(status_code=429, detail="Too many canvas recalls awaiting the editor; try again shortly")
    converted_masks: list[str] = []
    # Shielded: if this handler is cancelled, the conversion goes on (its worker thread cannot be stopped and may still
    # store masks), and `_discard_abandoned_conversion` takes it over.
    conversion = asyncio.ensure_future(
        asyncio.to_thread(_build_event, recall, queue_id, request_id, validated, current_user, converted_masks)
    )
    try:
        event = await asyncio.shield(conversion)
    except asyncio.CancelledError:
        cleanup = asyncio.create_task(_discard_abandoned_conversion(socket_io, request_id, conversion, converted_masks))
        _abandoned_conversions.add(cleanup)
        cleanup.add_done_callback(_abandoned_conversions.discard)
        raise
    except Exception:
        try:
            await asyncio.to_thread(_discard_images, converted_masks)
        finally:
            socket_io.release_canvas_recall(request_id)
        raise
    try:
        outcome = await socket_io.deliver_canvas_recall(event, timeout_seconds)
    finally:
        socket_io.release_canvas_recall(request_id)
    # The masks are kept unless the recall certainly committed nothing that could reference them: a tab may report
    # `failed` after some layers were committed, so only the reasons it gives before touching the canvas count.
    nothing_committed = outcome.status == "no_editor" or (
        outcome.status == "failed" and outcome.reason in NOTHING_COMMITTED_FAILURE_REASONS
    )
    if nothing_committed:
        await asyncio.to_thread(_discard_images, converted_masks)
    return CanvasRecallResponse(
        status=outcome.status,
        request_id=request_id,
        queue_id=queue_id,
        reason=outcome.reason,
        layers_added=outcome.layers_added,
        layer_ids=list(outcome.layer_ids),
        layers_removed=outcome.layers_removed,
        layers_updated=outcome.layers_updated,
        layers_missing=list(outcome.layers_missing),
    )


@canvas_recall_router.post(
    "/{queue_id}/mask/upload",
    operation_id="upload_canvas_recall_mask",
    response_model=CanvasRecallMaskUploadResponse,
    status_code=201,
    responses={
        201: {"description": "The mask was uploaded"},
        409: {"description": "Image storage maintenance is active"},
        415: {"description": "The file is not a readable image"},
    },
)
async def upload_canvas_recall_mask(
    current_user: CurrentUserOrDefault,
    file: UploadFile,
    queue_id: str = Path(..., description="The queue id to perform this operation on"),
) -> CanvasRecallMaskUploadResponse:
    """Upload a mask image for a canvas recall to reference as `mask_image_name`.

    Stored as a canvas asset of the current user, outside the gallery. Any image works: the recall's `mask_mode`
    says whether its alpha channel or its luminance marks the masked pixels.
    """
    await asyncio.to_thread(assert_image_move_maintenance_inactive)
    if not file.content_type or not file.content_type.startswith("image"):
        raise HTTPException(status_code=415, detail="Not an image")

    contents = await file.read()

    def _read_image() -> Image.Image:
        image = Image.open(io.BytesIO(contents))
        image.load()
        # Pillow keeps palette and single-colour transparency in `info`, which storage replaces with Invoke's own
        # metadata. Make it an alpha channel, which is what `alpha` and `auto` masks read.
        if "transparency" in image.info:
            image = _materialize_transparency(image)
        return image

    try:
        pil_image = await asyncio.to_thread(_read_image)
    except Exception:
        ApiDependencies.invoker.services.logger.error(traceback.format_exc())
        raise HTTPException(status_code=415, detail="Failed to read image")

    try:
        image_dto = await asyncio.to_thread(
            ApiDependencies.invoker.services.images.create,
            image=pil_image,
            image_origin=ResourceOrigin.EXTERNAL,
            image_category=ImageCategory.OTHER,
            is_intermediate=False,
            user_id=current_user.user_id,
        )
    except Exception:
        ApiDependencies.invoker.services.logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail="Failed to create image")

    return CanvasRecallMaskUploadResponse(
        image_name=image_dto.image_name, width=image_dto.width, height=image_dto.height
    )
