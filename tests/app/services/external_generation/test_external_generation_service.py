import dataclasses
import json
import logging
import re
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import (
    ExternalModelDefinitionMissingError,
    ExternalProviderCapabilityError,
    ExternalProviderNotConfiguredError,
    ExternalProviderNotFoundError,
)
from invokeai.app.services.external_generation.external_catalog import BUNDLED_CATALOG_DIR, ExternalCatalog
from invokeai.app.services.external_generation.external_catalog_folder import (
    load_external_catalog,
    restore_official_file,
)
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
    ExternalReferenceImage,
)
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.external_generation.protocols.openai_images import OpenAIImagesProfile
from invokeai.backend.model_manager.configs.external_api import (
    ExternalApiModelConfig,
    ExternalImageSize,
    ExternalModelCapabilities,
)
from tests.fixtures.external_catalog import (
    CATALOG,
    CATALOG_STARTERS,
    catalog_for,
    catalog_options,
    catalog_profile,
    catalog_starter,
)


class DummyProvider(ExternalProvider):
    def __init__(self, provider_id: str, configured: bool, result: ExternalGenerationResult | None = None) -> None:
        super().__init__(InvokeAIAppConfig(), logging.getLogger("test"))
        self.provider_id = provider_id
        self._configured = configured
        self._result = result
        self.last_request: ExternalGenerationRequest | None = None

    def is_configured(self) -> bool:
        return self._configured

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        self.last_request = request
        assert self._result is not None
        return self._result


def _build_model(capabilities: ExternalModelCapabilities) -> ExternalApiModelConfig:
    return ExternalApiModelConfig(
        key="external_test",
        name="External Test",
        provider_id="openai",
        provider_model_id="gpt-image-2",
        capabilities=capabilities,
    )


def _build_request(
    *,
    model: ExternalApiModelConfig,
    mode: str = "txt2img",
    seed: int | None = None,
    num_images: int = 1,
    width: int = 64,
    height: int = 64,
    init_image: Image.Image | None = None,
    mask_image: Image.Image | None = None,
    reference_images: list[ExternalReferenceImage] | None = None,
) -> ExternalGenerationRequest:
    return ExternalGenerationRequest(
        model=model,
        mode=mode,  # type: ignore[arg-type]
        prompt="A test prompt",
        seed=seed,
        num_images=num_images,
        width=width,
        height=height,
        image_size=None,
        init_image=init_image,
        mask_image=mask_image,
        reference_images=reference_images or [],
        metadata=None,
    )


def _make_image() -> Image.Image:
    return Image.new("RGB", (64, 64), color="black")


def test_generate_requires_registered_provider() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))
    request = _build_request(model=model)
    service = ExternalGenerationService({}, logging.getLogger("test"), catalog=CATALOG)

    with pytest.raises(ExternalProviderNotFoundError):
        service.generate(request)


def test_generate_requires_configured_provider() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))
    request = _build_request(model=model)
    provider = DummyProvider("openai", configured=False)
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=CATALOG)

    with pytest.raises(ExternalProviderNotConfiguredError):
        service.generate(request)


def test_generate_validates_mode_support() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))
    request = _build_request(model=model, mode="img2img", init_image=_make_image())
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    with pytest.raises(ExternalProviderCapabilityError, match="Mode 'img2img'"):
        service.generate(request)


def test_generate_requires_init_image_for_img2img() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["img2img"]))
    request = _build_request(model=model, mode="img2img")
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    with pytest.raises(ExternalProviderCapabilityError, match="requires an init image"):
        service.generate(request)


def test_generate_requires_mask_for_inpaint() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["inpaint"], mask_format="alpha"))
    request = _build_request(model=model, mode="inpaint", init_image=_make_image())
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    with pytest.raises(ExternalProviderCapabilityError, match="requires a mask"):
        service.generate(request)


def test_generate_validates_reference_images() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"], supports_reference_images=False))
    request = _build_request(
        model=model,
        reference_images=[ExternalReferenceImage(image=_make_image())],
    )
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    with pytest.raises(ExternalProviderCapabilityError, match="Reference images"):
        service.generate(request)


def test_generate_validates_limits() -> None:
    model = _build_model(
        ExternalModelCapabilities(
            modes=["txt2img"],
            supports_reference_images=True,
            max_reference_images=1,
            max_images_per_request=1,
        )
    )
    request = _build_request(
        model=model,
        num_images=2,
        reference_images=[
            ExternalReferenceImage(image=_make_image()),
            ExternalReferenceImage(image=_make_image()),
        ],
    )
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    with pytest.raises(ExternalProviderCapabilityError, match="supports at most"):
        service.generate(request)


def test_generate_validates_allowed_aspect_ratios() -> None:
    model = _build_model(
        ExternalModelCapabilities(
            modes=["txt2img"],
            allowed_aspect_ratios=["1:1", "16:9"],
            aspect_ratio_sizes={
                "1:1": ExternalImageSize(width=1024, height=1024),
                "16:9": ExternalImageSize(width=1344, height=768),
            },
        )
    )
    request = _build_request(model=model)
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    response = service.generate(request)
    assert response.images == []
    assert provider.last_request is not None
    assert provider.last_request.width == 1024
    assert provider.last_request.height == 1024


def test_generate_validates_allowed_aspect_ratios_with_bucket_sizes() -> None:
    model = _build_model(
        ExternalModelCapabilities(
            modes=["txt2img"],
            allowed_aspect_ratios=["1:1", "16:9"],
            aspect_ratio_sizes={
                "1:1": ExternalImageSize(width=1024, height=1024),
                "16:9": ExternalImageSize(width=1344, height=768),
            },
        )
    )
    request = _build_request(model=model, width=160, height=90)
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    response = service.generate(request)

    assert response.images == []
    assert provider.last_request is not None
    assert provider.last_request.width == 1344
    assert provider.last_request.height == 768


GPT_IMAGE_DEFAULTS = {"quality": "auto", "background": "auto"}


def _as_sent(request: ExternalGenerationRequest) -> ExternalGenerationRequest:
    """A gpt-image-2 request as the service hands it to the provider: with the catalog's profile and options, and the
    options that need an image input left out when there is none."""
    return dataclasses.replace(
        request,
        model=request.model.model_copy(update={"options": list(catalog_options("openai", "gpt-image-2"))}),
        protocol_profile=catalog_profile("openai", "gpt-image-2"),
        declared_options=catalog_options("openai", "gpt-image-2"),
        provider_options=GPT_IMAGE_DEFAULTS,
    )


def test_generate_happy_path() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"], supports_seed=True))
    request = _build_request(model=model, seed=42)
    result = ExternalGenerationResult(images=[ExternalGeneratedImage(image=_make_image(), seed=42)])
    provider = DummyProvider("openai", configured=True, result=result)
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    response = service.generate(request)

    assert response == dataclasses.replace(result, effective_options=GPT_IMAGE_DEFAULTS)
    assert provider.last_request == _as_sent(request)


def test_generate_resizes_inpaint_result_to_original_init_size() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["inpaint"], mask_format="alpha"))
    request = _build_request(
        model=model,
        mode="inpaint",
        width=128,
        height=128,
        init_image=_make_image(),
        mask_image=_make_image(),
    )
    generated_large = Image.new("RGB", (128, 128), color="black")
    result = ExternalGenerationResult(images=[ExternalGeneratedImage(image=generated_large, seed=1)])
    provider = DummyProvider("openai", configured=True, result=result)
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    response = service.generate(request)

    assert request.init_image is not None
    assert response.images[0].image.width == request.init_image.width
    assert response.images[0].image.height == request.init_image.height
    assert response.images[0].seed == 1


def test_generate_snaps_unlisted_ratio_when_model_has_no_bucket_sizes() -> None:
    """Models sized by resolution preset list ratios but no sizes; an off-ratio request keeps its area."""
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"], allowed_aspect_ratios=["1:1", "16:9"]))
    request = _build_request(model=model, width=1368, height=768)
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    service.generate(request)

    assert provider.last_request is not None
    assert (provider.last_request.width, provider.last_request.height) == (1360, 765)


def _required_inputs(capabilities: ExternalModelCapabilities) -> list[ExternalReferenceImage]:
    """The reference images a model that only edits needs before it takes any request."""
    return [ExternalReferenceImage(image=_make_image())] * (capabilities.min_input_images or 0)


def _starter_sizes() -> list[tuple[str, str, int, int, bool]]:
    """Every fixed size a txt2img external starter model offers: its resolution presets and ratio buckets."""
    cases: list[tuple[str, str, int, int, bool]] = []
    for starter in CATALOG_STARTERS:
        capabilities = starter.capabilities
        if capabilities is None or "txt2img" not in capabilities.modes:
            continue
        cases.extend(
            (starter.source, preset.aspect_ratio, preset.width, preset.height, False)
            for preset in capabilities.resolution_presets or []
        )
        cases.extend(
            (starter.source, ratio, size.width, size.height, True)
            for ratio, size in (capabilities.aspect_ratio_sizes or {}).items()
        )
    return cases


@pytest.mark.parametrize("source, ratio, width, height, is_bucket_size", _starter_sizes())
def test_starter_model_offered_sizes_are_accepted(
    source: str, ratio: str, width: int, height: int, is_bucket_size: bool
) -> None:
    """A size a model offers in its own presets must be accepted at (nearly) that size, even when its declared ratio
    is not in lowest terms ("21:9") and the preset is only approximately that ratio (1024x439)."""
    # The frontend's Canvas picks its provider request size from these capabilities and relies on this acceptance.
    starter = catalog_starter(source)
    assert starter.capabilities is not None
    provider_id, provider_model_id = source.removeprefix("external://").split("/", 1)
    model = ExternalApiModelConfig(
        key=source,
        name=starter.name,
        provider_id=provider_id,
        provider_model_id=provider_model_id,
        capabilities=starter.capabilities,
    )
    provider = DummyProvider(provider_id, configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({provider_id: provider}, logging.getLogger("test"), catalog=CATALOG)

    service.generate(
        _build_request(model=model, width=width, height=height, reference_images=_required_inputs(starter.capabilities))
    )

    sent = provider.last_request
    assert sent is not None
    if is_bucket_size:
        # Bucket sizes pass unchanged: the Canvas frames its output crop around this exact size.
        assert (sent.width, sent.height) == (width, height)
    else:
        # An approximate preset may snap onto its exact declared ratio (1024x819 -> 1025x820), never onto another
        # ratio. Exact 21:9 moves in 21x9 px steps, so a small preset (512x219 -> 504x216) can shift ~2%.
        ratio_width, ratio_height = (int(part) for part in ratio.split(":"))
        assert Fraction(sent.width, sent.height) == Fraction(ratio_width, ratio_height)
        assert sent.width == pytest.approx(width, rel=0.02)
        assert sent.height == pytest.approx(height, rel=0.02)


def test_generate_matches_declared_ratio_not_in_lowest_terms() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"], allowed_aspect_ratios=["1:1", "21:9"]))
    request = _build_request(model=model, width=2100, height=900)
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    service.generate(request)

    assert provider.last_request == _as_sent(request)


def test_generate_snapped_size_stays_within_max_image_size() -> None:
    model = _build_model(
        ExternalModelCapabilities(
            modes=["txt2img"],
            allowed_aspect_ratios=["1:1", "16:9"],
            max_image_size=ExternalImageSize(width=4096, height=4096),
        )
    )
    request = _build_request(model=model, width=4096, height=2400)
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    service.generate(request)

    assert provider.last_request is not None
    assert (provider.last_request.width, provider.last_request.height) == (4096, 2304)


def _starter_buckets() -> list[tuple[str, str, int, int]]:
    """Every ratio bucket a txt2img external starter model declares."""
    return [
        (starter.source, ratio, size.width, size.height)
        for starter in CATALOG_STARTERS
        if starter.capabilities is not None and "txt2img" in starter.capabilities.modes
        for ratio, size in (starter.capabilities.aspect_ratio_sizes or {}).items()
    ]


@pytest.mark.parametrize("source, ratio, width, height", _starter_buckets())
def test_starter_model_ratio_request_is_moved_to_its_bucket(source: str, ratio: str, width: int, height: int) -> None:
    """A request at a bucketed ratio but another size gets the bucket's size, even when the bucket's key is not in
    lowest terms (Seedream's "21:9" bucket for a 1568x672 request, which reduces to 7:3)."""
    starter = catalog_starter(source)
    assert starter.capabilities is not None
    provider_id, provider_model_id = source.removeprefix("external://").split("/", 1)
    model = ExternalApiModelConfig(
        key=source,
        name=starter.name,
        provider_id=provider_id,
        provider_model_id=provider_model_id,
        capabilities=starter.capabilities,
    )
    provider = DummyProvider(provider_id, configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({provider_id: provider}, logging.getLogger("test"), catalog=CATALOG)
    left, right = (int(part) for part in ratio.split(":"))

    service.generate(
        _build_request(
            model=model,
            width=left * 16,
            height=right * 16,
            reference_images=_required_inputs(starter.capabilities),
        )
    )

    assert provider.last_request is not None
    assert (provider.last_request.width, provider.last_request.height) == (width, height)


@pytest.mark.parametrize(
    "allowed, sizes, width, height, expected",
    [
        # A literally allowed ratio keeps its size even when a bucket is keyed in other terms.
        (["7:3"], {"21:9": (1536, 672)}, 1400, 600, (1400, 600)),
        (["1:1"], {"2:2": (512, 512)}, 1024, 1024, (1024, 1024)),
        (["21:9", "7:3"], {"21:9": (1680, 720)}, 1400, 600, (1400, 600)),
        # An exact bucket key wins over an equivalent one declared first.
        (["21:9", "7:3"], {"21:9": (1680, 720), "7:3": (1400, 600)}, 700, 300, (1400, 600)),
        # A bucket whose ratio is not allowed is never used; the request snaps to an allowed bucket.
        (["1:1"], {"21:9": (1536, 672), "1:1": (1024, 1024)}, 735, 315, (1024, 1024)),
        # A ratio key that str.isdigit() accepts but int() rejects is ignored, not a crash.
        (["²:1", "1:1"], None, 600, 600, (600, 600)),
        # So is one too long for int() to parse.
        (["1:1", "9" * 5000 + ":1"], None, 600, 1400, (917, 917)),
    ],
)
def test_generate_custom_ratio_declarations_keep_previous_sizes(
    allowed: list[str],
    sizes: dict[str, tuple[int, int]] | None,
    width: int,
    height: int,
    expected: tuple[int, int],
) -> None:
    """User-installed models may declare ratios and buckets in any spelling; equivalence matching must not change
    the size a request was previously sent at."""
    model = _build_model(
        ExternalModelCapabilities(
            modes=["txt2img"],
            allowed_aspect_ratios=allowed,
            aspect_ratio_sizes=None
            if sizes is None
            else {ratio: ExternalImageSize(width=w, height=h) for ratio, (w, h) in sizes.items()},
        )
    )
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog_for(model))

    service.generate(_build_request(model=model, width=width, height=height))

    assert provider.last_request is not None
    assert (provider.last_request.width, provider.last_request.height) == expected


def test_the_catalog_profile_of_a_model_reaches_its_provider() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))
    model = model.model_copy(update={"provider_model_id": "gpt-image-2"})
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=CATALOG)

    service.generate(_build_request(model=model))

    assert provider.last_request is not None
    assert isinstance(provider.last_request.protocol_profile, OpenAIImagesProfile)
    assert provider.last_request.protocol_profile == catalog_profile("openai", "gpt-image-2")


def test_a_model_without_a_catalog_entry_is_locked_and_never_reaches_its_provider() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))
    model = model.model_copy(update={"provider_model_id": "some-new-model"})
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=CATALOG)

    with pytest.raises(ExternalModelDefinitionMissingError, match="no definition in the external model catalog"):
        service.generate(_build_request(model=model))

    assert provider.last_request is None


def test_a_model_whose_catalog_entry_failed_to_load_names_the_error(tmp_path: Path) -> None:
    (tmp_path / "openai.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": {"id": "openai", "name": "OpenAI", "protocol": "openai_images", "base_url": "https://x"},
                "models": [{"provider_model_id": "gpt-image-2", "name": "Broken", "capabilities": {}}],
            }
        )
    )
    catalog = ExternalCatalog.load(tmp_path, logging.getLogger("test"), "7.1.0")
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog)

    with pytest.raises(ExternalModelDefinitionMissingError, match=r"openai\.json: models\[0\]\.description"):
        service.generate(_build_request(model=_build_model(ExternalModelCapabilities(modes=["txt2img"]))))

    assert provider.last_request is None


def _refusal(service: ExternalGenerationService, model: ExternalApiModelConfig) -> str:
    with pytest.raises(ExternalModelDefinitionMissingError) as raised:
        service.generate(_build_request(model=model))
    return str(raised.value)


def test_following_the_advice_for_a_missing_definition_unlocks_the_model(tmp_path: Path) -> None:
    app_config = InvokeAIAppConfig()
    app_config._root = tmp_path
    logger = logging.getLogger("test")
    result = ExternalGenerationResult(images=[ExternalGeneratedImage(image=_make_image())])
    provider = DummyProvider("openai", configured=True, result=result)
    service = ExternalGenerationService({"openai": provider}, logger, catalog=load_external_catalog(app_config, logger))
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))
    model = model.model_copy(update={"provider_model_id": "my-own-model"})

    message = _refusal(service, model)

    assert "#models-that-lose-their-definition" in message
    # Everything below comes from the message: which IDs, what kind of file, which folder.
    model_id, provider_id = re.search(r"provider_model_id '([^']+)' for provider '([^']+)'", message).groups()
    kind, folder = re.search(r"to a (\w+) file of your own in the (\w+) folder", message).groups()
    assert "copying the nearest entry of the provider's official file" in message
    official = json.loads((BUNDLED_CATALOG_DIR / f"{provider_id}.json").read_text(encoding="utf-8"))
    nearest = next(entry for entry in official["models"] if entry["provider_model_id"] == "gpt-image-2")
    document = {
        "schema_version": 1,
        "provider_id": provider_id,
        "models": [{**nearest, "provider_model_id": model_id, "name": "Mine"}],
    }
    (tmp_path / folder / f"mine.{kind.lower()}").write_text(json.dumps(document), encoding="utf-8")
    service.reload(load_external_catalog(app_config, logger), {"openai": provider})

    assert service.generate(_build_request(model=model)).images == result.images
    # The copied entry brings the request format of its model along.
    assert provider.last_request is not None
    assert provider.last_request.protocol_profile == OpenAIImagesProfile(api_family="gpt_image", timeout_seconds=300)


def test_following_the_advice_for_a_deleted_provider_file_unlocks_the_model(tmp_path: Path) -> None:
    app_config = InvokeAIAppConfig()
    app_config._root = tmp_path
    logger = logging.getLogger("test")
    result = ExternalGenerationResult(images=[ExternalGeneratedImage(image=_make_image())])
    provider = DummyProvider("openai", configured=True, result=result)
    load_external_catalog(app_config, logger)
    (app_config.external_models_path / "openai.json").unlink()
    service = ExternalGenerationService({}, logger, catalog=load_external_catalog(app_config, logger))
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))

    message = _refusal(service, model)

    # An entry for the model alone would not load without its provider.
    assert "Add an entry" not in message
    assert "provider 'openai' is not in the catalog" in message
    assert "Restore that provider's file" in message
    restore_official_file(
        BUNDLED_CATALOG_DIR, app_config.external_models_path, "openai.json", logger, expected_sha256=None
    )
    service.reload(load_external_catalog(app_config, logger), {"openai": provider})

    assert service.generate(_build_request(model=model)).images == result.images


def test_catalog_capabilities_win_over_a_stale_stored_record() -> None:
    """A record stored by an older Invoke allows one image; the catalog says 15, and the catalog decides."""
    stale = ExternalApiModelConfig(
        key="seedream_stale",
        name="Seedream 5.0",
        provider_id="seedream",
        provider_model_id="seedream-5-0-260128",
        capabilities=ExternalModelCapabilities(modes=["txt2img"], max_images_per_request=1),
    )
    provider = DummyProvider("seedream", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"seedream": provider}, logging.getLogger("test"), catalog=CATALOG)

    service.generate(_build_request(model=stale, num_images=2))

    assert provider.last_request is not None
    shipped = catalog_starter("external://seedream/seedream-5-0-260128")
    assert provider.last_request.model.capabilities == shipped.capabilities
    assert provider.last_request.model.capabilities.max_images_per_request == 15


def test_a_reloaded_catalog_replaces_providers_and_definitions_together() -> None:
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))
    old = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    new = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": old}, logging.getLogger("test"), catalog=CATALOG)

    replacement = catalog_for(model.model_copy(update={"provider_model_id": "gpt-image-2"}))
    service.reload(replacement, {"openai": new})
    service.generate(_build_request(model=model))

    assert service.catalog is replacement
    assert old.last_request is None
    assert new.last_request is not None


def test_a_model_that_needs_a_newer_invoke_fails_with_the_version_it_needs(tmp_path: Path) -> None:
    (tmp_path / "openai.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": {"id": "openai", "name": "OpenAI", "protocol": "openai_images", "base_url": "https://x"},
                "models": [{"provider_model_id": "gpt-image-9", "name": "GPT Image 9", "min_invoke_version": "9.0.0"}],
            }
        )
    )
    catalog = ExternalCatalog.load(tmp_path, logging.getLogger("test"), "7.1.0")
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"])).model_copy(
        update={"provider_model_id": "gpt-image-9", "name": "GPT Image 9"}
    )
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=catalog)

    with pytest.raises(ExternalProviderCapabilityError, match=r"GPT Image 9 requires Invoke 9\.0\.0 or newer"):
        service.generate(_build_request(model=model))

    assert provider.last_request is None


def test_a_record_is_matched_to_its_catalog_entry_by_ids_not_by_source() -> None:
    """The record's source says only how it was installed; its provider and model IDs pick the definition."""
    own = ExternalModelCapabilities(modes=["txt2img"], max_images_per_request=1, supports_seed=True)
    aliased = ExternalApiModelConfig(
        key="openai_alias",
        name="My GPT Image",
        provider_id="openai",
        provider_model_id="gpt-image-2",
        source="external://openai/my-alias",
        capabilities=own,
    )
    provider = DummyProvider("openai", configured=True, result=ExternalGenerationResult(images=[]))
    service = ExternalGenerationService({"openai": provider}, logging.getLogger("test"), catalog=CATALOG)

    service.generate(_build_request(model=aliased))

    assert provider.last_request is not None
    assert provider.last_request.model.capabilities == catalog_starter("external://openai/gpt-image-2").capabilities
    assert provider.last_request.protocol_profile == catalog_profile("openai", "gpt-image-2")


def test_every_model_of_a_provider_that_needs_a_newer_invoke_fails_with_the_version_it_needs(tmp_path: Path) -> None:
    (tmp_path / "openai.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": {
                    "id": "openai",
                    "name": "OpenAI",
                    "protocol": "openai_images",
                    "base_url": "https://x",
                    "min_invoke_version": "9.0.0",
                },
                "models": [],
            }
        )
    )
    catalog = ExternalCatalog.load(tmp_path, logging.getLogger("test"), "7.1.0")
    model = _build_model(ExternalModelCapabilities(modes=["txt2img"]))
    service = ExternalGenerationService({}, logging.getLogger("test"), catalog=catalog)

    with pytest.raises(ExternalProviderCapabilityError, match=r"requires Invoke 9\.0\.0 or newer"):
        service.generate(_build_request(model=model))
