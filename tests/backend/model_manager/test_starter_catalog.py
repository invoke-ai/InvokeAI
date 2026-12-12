from dataclasses import replace

from invokeai.backend.model_manager.configs.main import Main_Checkpoint_ZImage_Config, Main_GGUF_Wan_Config
from invokeai.backend.model_manager.configs.vae import VAE_Checkpoint_FLUX_Config
from invokeai.backend.model_manager.starter_catalog import (
    InstalledStarters,
    StarterCatalog,
    StarterDevice,
    StarterHardware,
    StarterRow,
    resolve_catalog,
)
from invokeai.backend.model_manager.starter_models import STARTER_MODELS
from invokeai.backend.model_manager.starter_models.common import z_image_qwen3_encoder_fp4
from invokeai.backend.model_manager.starter_models.flux import flux_vae
from invokeai.backend.model_manager.starter_models.wan import (
    wan_22_t2v_a14b_low_gguf_q4_k_m,
    wan_22_t2v_a14b_low_gguf_q8_0,
)
from invokeai.backend.model_manager.starter_models.z_image import z_image_turbo_int8
from invokeai.backend.model_manager.taxonomy import ModelFormat, ModelType
from tests.fixtures.model_roles import text_llm_qwen3_folder

_GIB = 2**30
_GPU = StarterDevice(id="cuda:0", name="RTX 4070", kind="cuda", memory_bytes=12 * _GIB)
_HARDWARE = StarterHardware(
    devices=(_GPU,), ram=32 * _GIB, free=412 * _GIB, fp16=True, working_memory=3 * _GIB, partial_loading=True
)


def _row(catalog: StarterCatalog, name: str) -> StarterRow:
    return next(r for r in catalog.rows if r.name == name)


def test_every_local_release_is_reachable_and_each_plan_is_complete():
    catalog = resolve_catalog(InstalledStarters([]), _HARDWARE)
    models = {m.source: m for m in STARTER_MODELS if m.type != ModelType.ExternalImageGenerator}
    reachable = set()
    for row in catalog.rows:
        assert len({b.label for b in row.builds}) == len(row.builds)
        for build in row.builds:
            sources = [f.source for f in build.files]
            assert sources[0] == build.source
            assert len(set(sources)) == len(sources)
            assert {d.source for d in models[build.source].dependencies or []} <= set(sources)
            reachable.update(sources)
            if any(f.size_bytes is None for f in build.files):
                assert build.download_bytes is None
                assert build.fit == "unknown"
    assert models.keys() <= reachable


def test_reference_offer_and_library_repair_reuse_only_matching_parts():
    empty = resolve_catalog(InstalledStarters([]), _HARDWARE)
    first = empty.rows[0]
    assert empty.offer and empty.offer.source == first.builds[0].source == z_image_turbo_int8.source
    assert len(first.builds) == 7
    assert [f.source for f in first.builds[0].files] == [
        z_image_turbo_int8.source,
        z_image_qwen3_encoder_fp4.source,
        flux_vae.source,
    ]
    assert first.builds[0].download_bytes == 10_015_721_877
    assert first.builds[0].gated is False

    main = Main_Checkpoint_ZImage_Config.model_construct(
        key="int8", name="renamed", source=z_image_turbo_int8.source, file_size=6_201_001_296
    )
    vae = VAE_Checkpoint_FLUX_Config.model_construct(
        key="shared", name="my VAE", source="black-forest-labs/FLUX.1-schnell::ae.safetensors", file_size=335_304_388
    )
    partial = resolve_catalog(InstalledStarters([main, vae]), _HARDWARE)
    repair = _row(partial, "Z-Image Turbo").builds[0]
    assert [f.installed_key for f in repair.files] == ["int8", None, "shared"]
    assert repair.download_bytes == 3_479_416_193

    ready = resolve_catalog(InstalledStarters([main, vae, text_llm_qwen3_folder("encoder")]), _HARDWARE)
    z_image = _row(ready, "Z-Image Turbo")
    assert z_image.builds[0].download_bytes == 0
    q8 = next(b for b in z_image.builds if b.label.startswith("GGUF Q8"))
    assert q8.download_bytes == 6_577_440_704
    assert [f.installed_key for f in q8.files] == [None, "encoder", "shared"]
    assert all(b.download_bytes != 0 for b in _row(ready, "Z-Image Qwen3 4B").builds)
    krea = _row(ready, "Krea-2 Turbo")
    assert all(f.installed_key is None for b in krea.builds for f in b.files)


def test_pair_is_one_build_even_if_wrong_precision_installed():
    other = Main_GGUF_Wan_Config.model_construct(
        key="other",
        name=wan_22_t2v_a14b_low_gguf_q4_k_m.name,
        source=wan_22_t2v_a14b_low_gguf_q8_0.source,
        file_size=15_404_970_496,
    )
    catalog = resolve_catalog(InstalledStarters([other]), _HARDWARE)
    builds = _row(catalog, "Wan 2.2 T2V A14B").builds
    q4 = next(b for b in builds if b.label == "GGUF Q4_K_M")
    q8 = next(b for b in builds if b.label == "GGUF Q8_0")
    assert q4.files[-1].source == wan_22_t2v_a14b_low_gguf_q4_k_m.source
    assert q4.files[-1].installed_key is None
    assert q8.files[-1].installed_key == "other"
    assert all(b.source != other.source for r in catalog.rows for b in r.builds)


def test_mixed_devices_require_the_worst_fit_and_preview_does_not_reassign_workers():
    small = StarterDevice(id="xpu:0", name="Arc", kind="xpu", memory_bytes=5 * _GIB)
    hardware = replace(_HARDWARE, devices=(_GPU, small))
    installed = InstalledStarters([])
    combined = resolve_catalog(installed, hardware)
    assert not combined.offer
    assert all(b.fit == "slower" for b in _row(combined, "Z-Image Turbo").builds if b.label == "int8")
    nf4 = next(b for b in _row(combined, "Ideogram 4").builds if b.label == "NF4 pipeline")
    assert nf4.fit == "blocked" and nf4.reason
    preview = resolve_catalog(installed, hardware, device="cuda:0")
    assert preview.devices == [_GPU, small]
    assert _row(preview, "Z-Image Turbo").builds[0].fit == "fits"
    assert preview.offer is None


def test_hard_disk_limit_differs_from_missing_measurements_and_cpu():
    installed = InstalledStarters([])
    insufficient = resolve_catalog(installed, replace(_HARDWARE, free=1))
    assert insufficient.offer is None
    assert all(b.fit == "blocked" for b in _row(insufficient, "Z-Image Turbo").builds)
    vm = _GPU.model_copy(update={"memory_bytes": None})
    unknown = resolve_catalog(installed, replace(_HARDWARE, devices=(vm,)))
    assert unknown.offer is None
    assert _row(unknown, "Z-Image Turbo").builds[0].fit == "unknown"
    cpu = StarterDevice(id="cpu", name="CPU", kind="cpu", memory_bytes=None)
    local = resolve_catalog(installed, replace(_HARDWARE, devices=(cpu,), fp16=False))
    assert local.offer is None
    build = _row(local, "Dreamshaper 8").builds[0]
    assert build.fit == "slower" and build.estimated and build.download_bytes == 5_482_647_346
    mac = StarterDevice(id="mps", name="Apple Silicon", kind="mps", memory_bytes=10 * _GIB)
    shared = resolve_catalog(installed, replace(_HARDWARE, devices=(mac,), ram=16 * _GIB))
    assert shared.offer and shared.offer.source == "RunDiffusion/Juggernaut-XL-v9"
    assert _row(shared, "Dreamshaper 8").builds[0].download_bytes == 2_742_212_788


def test_missing_records_count_towards_repair_but_available_encoder_alternatives_win():
    main = Main_Checkpoint_ZImage_Config.model_construct(
        key="main", name="main", source=z_image_turbo_int8.source, file_size=6_201_001_296
    )
    missing = text_llm_qwen3_folder("gone").model_copy(update={"source": z_image_qwen3_encoder_fp4.source})
    alternate = text_llm_qwen3_folder("alternate")
    unrelated = text_llm_qwen3_folder("unrelated", None)
    checked = []

    def is_missing(record):
        checked.append(record.key)
        return record.key in {"main", "gone"}

    indexed = InstalledStarters([main, alternate, missing, unrelated], is_missing=is_missing)
    catalog = resolve_catalog(indexed, _HARDWARE)
    build = next(b for b in _row(catalog, "Z-Image Turbo").builds if b.source == z_image_turbo_int8.source)
    assert [(f.installed_key, f.missing_key) for f in build.files] == [
        (None, "main"),
        ("alternate", None),
        (None, None),
    ]
    assert build.download_bytes == 6_536_305_684
    assert not indexed.legacy_model(z_image_turbo_int8).is_installed
    assert sorted(checked) == ["alternate", "gone", "main"]


def test_storage_lookup_distinguishes_checkpoints_pipelines_and_packed_builds():
    catalog = resolve_catalog(InstalledStarters([]), _HARDWARE)
    for name in ("Z-Image Turbo", "FLUX.2 Klein 4B"):
        formats = {build.label: build.storage_format for build in _row(catalog, name).builds}
        assert formats["Full pipeline"] == ModelFormat.Diffusers
        assert formats["FP8"] == ModelFormat.Checkpoint
        assert formats["SDNQ uint4"] == ModelFormat.SDNQQuantized
    assert (
        next(b for b in _row(catalog, "FLUX.1 schnell").builds if b.label == "NF4").storage_format
        == ModelFormat.BnbQuantizednf4b
    )
