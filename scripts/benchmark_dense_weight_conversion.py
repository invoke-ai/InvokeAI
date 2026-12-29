"""Qualify discrete-CUDA FP8 and INT8 convert-on-load against CPU on the same target.

Run from the repository root with ``python -m scripts.benchmark_dense_weight_conversion``.
The benchmark writes one synthetic BF16 weight at a time and emits JSON lines. Linux and
Windows process RSS is sampled every 5 ms and can miss shorter-lived peaks. CUDA peaks
are PyTorch allocator counters for the selected device, with the pre-read values included.
"""

import argparse
import hashlib
import json
import platform
import statistics
import sys
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import psutil
import torch
from safetensors.torch import save_file

from invokeai.backend.quantization import dense_weights, torch_builds
from invokeai.backend.util.nvml import driver_version

FORMATS = ("fp8_invokeai", "int8")
DISTRIBUTIONS = ("normal", "outliers")
PROJECTIONS = {
    "Krea-2": (
        (2560, 2560),
        (6912, 2560),
        (2560, 6912),
        (6144, 6144),
        (1536, 6144),
        (16384, 6144),
        (6144, 16384),
    ),
    "Z-Image": ((3840, 3840), (10240, 3840), (3840, 10240)),
    "LTX-2.5": (
        (4096, 4096),
        (2048, 2048),
        (2048, 4096),
        (4096, 2048),
        (16384, 4096),
        (4096, 16384),
        (8192, 2048),
        (2048, 8192),
    ),
}
BOUNDARY = (8192, 16384)
type DeviceProfile = tuple[str, tuple[int, int], int]

FP8_CUTOFF_SHAPES = ((128, 2048), (256, 2048), (511, 2048), (512, 2048), (513, 2048), (1024, 2048))


@dataclass
class Sample:
    seconds: float
    rss_before_bytes: int
    peak_rss_bytes: int
    gpu_allocated_before_bytes: int
    gpu_reserved_before_bytes: int
    peak_gpu_allocated_bytes: int
    peak_gpu_reserved_bytes: int


def measure[T](operation: Callable[[], T], device: torch.device, *, sample_rss: bool = True) -> tuple[T, Sample]:
    process = psutil.Process()
    stop = Event()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    rss_before = peak_rss = process.memory_info().rss

    def poll_rss() -> None:
        nonlocal peak_rss
        while not stop.wait(0.005):
            peak_rss = max(peak_rss, process.memory_info().rss)

    if sample_rss:
        sampler = Thread(target=poll_rss)
        sampler.start()
    try:
        start = perf_counter()
        output = operation()
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
    finally:
        if sample_rss:
            stop.set()
            sampler.join()
    peak_rss = max(peak_rss, process.memory_info().rss)
    return output, Sample(elapsed, rss_before, peak_rss, allocated, reserved, peak_allocated, peak_reserved)


def write_fixture(path: Path, shape: tuple[int, int], distribution: str) -> None:
    generator = torch.Generator().manual_seed(10719)
    weight = torch.empty(shape, dtype=torch.bfloat16)
    for rows in weight.split(256):
        values = torch.randn(rows.shape, generator=generator)
        if distribution == "outliers":
            values.mul_(2.0 ** torch.randint(-11, 12, (rows.shape[0], 1), generator=generator))
        rows.copy_(values)
    if distribution == "outliers":
        weight[0].zero_()
        weight[1, :8] = torch.tensor(
            [0.0, -0.0, 2.0**-133, -(2.0**-133), 2.0**-126, -(2.0**-126), 2.0**16, -(2.0**16)],
            dtype=weight.dtype,
        )
    save_file({"proj.weight": weight}, path)


def check_bytes(reference: dense_weights.DenseWeights, actual: dense_weights.DenseWeights, storage: str) -> None:
    expected_keys = {"proj.weight", "proj.weight_scale"}
    if storage == "int8":
        expected_keys.add("proj.comfy_quant")
    expected_generated_fp8 = frozenset({"proj"}) if storage == "fp8_invokeai" else frozenset()
    for output in (reference, actual):
        if (
            output.generated_fp8 != expected_generated_fp8
            or output.nvfp4_payloads
            or output.state_dict.keys() != expected_keys
        ):
            raise AssertionError(
                f"Expected {storage} output, got {output.state_dict.keys()} and {output.generated_fp8}"
            )
    for name in sorted(expected_keys):
        left, right = reference.state_dict[name], actual.state_dict[name]
        if (
            left.device.type != "cpu"
            or right.device.type != "cpu"
            or left.dtype != right.dtype
            or left.shape != right.shape
        ):
            raise AssertionError(f"Result dtype, shape, or storage device differs for {name}")
        if not torch.equal(left.flatten().view(torch.uint8), right.flatten().view(torch.uint8)):
            raise AssertionError(f"Result bytes differ for {name}")


@contextmanager
def conversion_route(backend: str, profile: DeviceProfile | None, *, bypass_fp8_cutoff: bool = False):
    with ExitStack() as stack:
        if backend == "cpu":
            stack.enter_context(patch.object(dense_weights, "is_wsl2_rtx3060_build", return_value=False))
        elif profile is not None:
            # Select the existing dedicated planner with this card's identity and its real live budget.
            stack.enter_context(patch.object(dense_weights, "is_wsl2_rtx3060_build", return_value=True))
            stack.enter_context(patch.object(dense_weights, "WSL2_RTX3060_DEVICE_PROFILE", profile))
        if bypass_fp8_cutoff:
            stack.enter_context(patch.object(dense_weights, "_FP8_RTX3060_MIN_SOURCE_BYTES", 0))
        yield


def summarize(samples: dict[str, list[dict]]) -> dict:
    medians = {
        backend: statistics.median(sample["seconds"] for sample in values) for backend, values in samples.items()
    }
    speedup = medians["cpu"] / medians["cuda"] if len(medians) == 2 else None
    return {"median_seconds": medians, "speedup": speedup, "samples": samples}


def require_checkpoint_plan(
    planned: dict[str, torch.device], backend: str, storage: str, device: torch.device, reason: str | None
) -> None:
    devices = Counter(map(str, planned.values()))
    cuda_layers = devices[str(device)]
    cpu_layers = devices["cpu"]
    valid = bool(planned) and cpu_layers + cuda_layers == len(planned)
    if backend == "cpu":
        valid = valid and not cuda_layers
    else:
        valid = valid and cuda_layers > 0 and (storage == "fp8_invokeai" or not cpu_layers)
    if not valid:
        raise RuntimeError(f"{storage} checkpoint cannot qualify on {backend}: planned {dict(devices)}; {reason or ''}")


def require_int8_cuda_rotation(candidates: list[dense_weights._Candidate]) -> dense_weights.Int8Rotation:
    rotation = candidates[0].int8_rotation if candidates else None
    if rotation is None or any(candidate.int8_rotation != rotation for candidate in candidates):
        raise RuntimeError("Expected one planned discrete CUDA INT8 rotation strategy")
    return rotation


def installed_checkpoint_digest(
    model: torch.nn.Module, storage: str, converted: set[str], *, hash_payloads: bool
) -> str | None:
    dtype = torch.int8 if storage == "int8" else dense_weights.FP8_DTYPE
    packed = {
        path: module
        for path, module in model.named_modules()
        if getattr(getattr(module, "weight", None), "dtype", None) == dtype
    }
    if packed.keys() != converted:
        missing, unexpected = sorted(converted - packed.keys()), sorted(packed.keys() - converted)
        raise RuntimeError(f"Installed {storage} layers differ from conversion results: {missing=}, {unexpected=}")
    digest = hashlib.sha256() if hash_payloads else None
    for path, module in sorted(packed.items()):
        scale = getattr(module, "weight_scale", None)
        if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
            raise RuntimeError(f"Missing FP32 scale for installed {storage} layer {path}")
        if storage == "int8":
            if not module.convrot or module.group_size != dense_weights.CONVROT_GROUP_SIZE:
                raise RuntimeError(f"Invalid ConvRot configuration for installed INT8 layer {path}")
        for name, tensor in (("weight", module.weight), ("weight_scale", scale)):
            if tensor.device.type != "cpu" or not tensor.is_contiguous():
                raise RuntimeError(f"Cannot hash {storage} {path}.{name} without a copy")
            if digest is not None:
                digest.update(f"{path}.{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode("utf-8"))
                digest.update(memoryview(tensor.detach().view(-1).view(torch.uint8).numpy()))
    return digest.hexdigest() if digest is not None else None


def run_case(
    path: Path,
    shape: tuple[int, int],
    storage: dense_weights.DenseStorage,
    family: str,
    distribution: str,
    device: torch.device,
    warmups: int,
    pairs: int,
    cutoff_probe: bool,
    profile: DeviceProfile | None,
    emit: Callable[[dict], None],
) -> None:
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(shape[1], shape[0], bias=False, device="meta", dtype=torch.bfloat16)
    kwargs = {
        "storage": storage,
        "device": device,
        "targets": frozenset({"proj"}),
        "skip_patterns": (),
        "select": None,
        "convert": None,
    }
    below_cutoff = (
        cutoff_probe and shape[0] * shape[1] * torch.bfloat16.itemsize <= dense_weights._FP8_RTX3060_MIN_SOURCE_BYTES
    )

    def check_plan(*expected_devices: str) -> list[dense_weights._Candidate]:
        plan = dense_weights.plan_dense_weights(path, model, torch.bfloat16, **kwargs)
        planned = [(str(candidate.encode_device), candidate.row_chunk) for candidate in plan._candidates]
        if not plan.available or len(planned) != 1 or planned[0][0] not in expected_devices:
            raise RuntimeError(
                f"{storage} {shape} {distribution}: expected {expected_devices} conversion, "
                f"planner returned {planned}: {plan.reason}"
            )
        return plan._candidates

    automatic_devices = ("cpu", str(device)) if profile is not None else ("cpu" if below_cutoff else str(device),)
    (production,) = check_plan(*automatic_devices)
    with conversion_route("cpu", profile):
        (cpu,) = check_plan("cpu")
    with conversion_route("cuda", profile, bypass_fp8_cutoff=below_cutoff):
        cuda_plan = check_plan(str(device))
    (cuda,) = cuda_plan
    cuda_rotation = require_int8_cuda_rotation(cuda_plan) if storage == "int8" else None
    encode_int8 = dense_weights._encode_int8_weight

    def read(backend: str, *, timed: bool = False) -> tuple[dense_weights.DenseWeights, dict]:
        def reserve(_cache_bytes: int, /, *, host_bytes_needed: int) -> None:
            nonlocal requested_host_bytes
            requested_host_bytes = max(requested_host_bytes, host_bytes_needed)

        def observe_int8(*args, **encoder_kwargs):
            nonlocal observed_int8
            target = encoder_kwargs.get("encode_device")
            rotation = encoder_kwargs.get("rotation_strategy")
            if target != device or rotation != cuda_rotation:
                raise RuntimeError(
                    f"INT8 CUDA encoder dispatched {target} / {rotation}, expected {device} / {cuda_rotation}"
                )
            observed_int8 = True
            return encode_int8(*args, **encoder_kwargs)

        requested_host_bytes = 0
        observed_int8 = False
        check_cuda_int8 = backend == "cuda" and cuda_rotation is not None
        with (
            conversion_route(backend, profile, bypass_fp8_cutoff=backend == "cuda" and below_cutoff),
            patch.object(dense_weights, "_encode_int8_weight", observe_int8) if check_cuda_int8 else nullcontext(),
        ):
            output, sample = measure(
                lambda: dense_weights.read_dense_weights(path, model, torch.bfloat16, reserve=reserve, **kwargs),
                device,
                sample_rss=timed,
            )
        if output is None:
            raise RuntimeError(f"Reader declined to convert {storage} {shape} {distribution} on {backend}")
        if check_cuda_int8 and not observed_int8:
            raise RuntimeError(f"INT8 {shape} {distribution}: the planned CUDA encoder was not called")
        if (sample.peak_gpu_allocated_bytes > sample.gpu_allocated_before_bytes) != (backend == "cuda"):
            raise RuntimeError(
                f"Unexpected CUDA allocator activity converting {storage} {shape} {distribution} on {backend}"
            )
        return output, asdict(sample) | {"requested_host_bytes": requested_host_bytes}

    for pair in range(warmups):
        for backend in ("cpu", "cuda") if pair % 2 == 0 else ("cuda", "cpu"):
            read(backend)
    samples: dict[str, list[dict]] = {"cpu": [], "cuda": []}
    for pair in range(pairs):
        order = ("cpu", "cuda") if pair % 2 == 0 else ("cuda", "cpu")
        for backend in order:
            output, sample = read(backend, timed=True)
            samples[backend].append(sample)
            del output
    reference, _ = read("cpu")
    candidate, _ = read("cuda")
    try:
        check_bytes(reference, candidate, storage)
    except AssertionError as error:
        raise AssertionError(f"{storage} {shape} {distribution}: {error}") from error
    emit(
        dict(
            family=family,
            shape=shape,
            storage=storage,
            distribution=distribution,
            parity="exact",
            production_device=str(production.encode_device),
            cuda_plan="candidate" if profile is not None else "production",
            fp8_cutoff_bypassed=below_cutoff,
            row_chunks={"cpu": cpu.row_chunk, "cuda": cuda.row_chunk, "production": production.row_chunk},
            **({"int8_rotation": cuda_rotation.value} if cuda_rotation is not None else {}),
            **summarize(samples),
        )
    )


def run_checkpoint(
    args: argparse.Namespace, device: torch.device, profile: DeviceProfile | None, emit: Callable[[dict], None]
) -> None:
    """Time the real loader through a cold application cache, then verify cache reuse."""
    from invokeai.app.services.config.config_default import InvokeAIAppConfig
    from invokeai.app.services.model_load.model_load_default import ModelLoadService
    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
    from invokeai.backend.model_manager.taxonomy import SubModelType
    from invokeai.backend.util.devices import TorchDevice

    checkpoint = args.checkpoint.resolve(strict=True)
    if not checkpoint.is_file() or checkpoint.suffix != ".safetensors":
        raise SystemExit("--checkpoint requires a local BF16 safetensors transformer checkpoint")
    record = ModelConfigFactory.from_model_on_disk(checkpoint, hash_algo="random", allow_unknown=False).config
    if record is None or not hasattr(record, "default_settings"):
        raise SystemExit(f"Could not identify a supported transformer in {checkpoint}")

    config = InvokeAIAppConfig(device=str(device), precision="bfloat16", generation_devices=[str(device)])
    cache = ModelCache(
        execution_device_working_mem_gb=config.device_working_mem_gb,
        enable_partial_loading=config.enable_partial_loading,
        keep_ram_copy_of_weights=False,
        execution_device=device,
        shared_cpu_weights=None,
    )
    TorchDevice.set_session_device(device)
    service = ModelLoadService(config, cache)

    def benchmark_storage(storage: str) -> dict:
        settings = record.default_settings or MainModelDefaultSettings()
        selected = record.model_copy(
            update={"default_settings": settings.model_copy(update={"weight_storage": storage})}
        )
        encoder_name = "_encode_int8_weight" if storage == "int8" else "_encode_scaled_fp8_weight"
        encode = getattr(dense_weights, encoder_name)
        plan_dense = dense_weights._plan_dense_weights

        def load():
            return service.load_model(selected, SubModelType.Transformer)

        def run_trial(backend: str, *, timed: bool) -> dict:
            planned: dict[str, torch.device] = {}
            cuda_rotation = None
            attempted: Counter[str] = Counter()
            succeeded: dict[str, str] = {}
            dense_fallbacks: list[str] = []
            encode_seconds = 0.0

            def observe_plan(*positional, **kwargs):
                nonlocal cuda_rotation
                with conversion_route(backend, profile):
                    plan = plan_dense(*positional, **kwargs)
                planned.update((candidate.path, candidate.encode_device) for candidate in plan._candidates)
                require_checkpoint_plan(planned, backend, storage, device, plan.reason)
                if storage == "int8" and backend == "cuda":
                    rotation = require_int8_cuda_rotation(plan._candidates)
                    if cuda_rotation is not None and rotation != cuda_rotation:
                        raise RuntimeError(f"INT8 CUDA rotation changed from {cuda_rotation} to {rotation}")
                    cuda_rotation = rotation
                return plan

            def observe_encoder(weight, path, dtype, chunk, *extra, **kwargs):
                nonlocal encode_seconds
                target = (kwargs.get("encode_device") or weight.device) if storage == "int8" else extra[0]
                if target != planned.get(path):
                    raise RuntimeError(f"{storage} layer {path} changed from {planned.get(path)} to {target}")
                rotation = kwargs.get("rotation_strategy")
                if cuda_rotation is not None and rotation != cuda_rotation:
                    raise RuntimeError(f"INT8 layer {path} dispatched rotation {rotation}, expected {cuda_rotation}")
                attempted[str(target)] += 1
                start = perf_counter()
                result = encode(weight, path, dtype, chunk, *extra, **kwargs)
                # The production encoders return CPU payloads and include the synchronous output transfer.
                encode_seconds += perf_counter() - start
                if result is None:
                    dense_fallbacks.append(path)
                else:
                    succeeded[path] = str(target)
                return result

            with (
                patch.object(dense_weights, "_plan_dense_weights", observe_plan),
                patch.object(dense_weights, encoder_name, observe_encoder),
            ):
                loaded, sample = measure(load, device, sample_rss=timed)
                if dense_fallbacks or not planned or planned.keys() != succeeded.keys():
                    counts = Counter(succeeded.values())
                    raise RuntimeError(
                        f"{storage} checkpoint failed {backend} qualification: {dict(attempted)=}, "
                        f"converted={dict(counts)}, {dense_fallbacks=}"
                    )
                cached, cache_sample = measure(load, device, sample_rss=False)
                if cached.model is not loaded.model or sum(attempted.values()) != len(planned):
                    raise RuntimeError("Second load did not reuse the same model cache entry")
                with loaded.model_in_ram(), cached.model_in_ram():
                    digest = installed_checkpoint_digest(loaded.model, storage, set(succeeded), hash_payloads=timed)
                del loaded, cached
            if not service.drop_cached_models([selected.key]):
                raise RuntimeError("Could not evict the loaded benchmark model")
            return {
                **asdict(sample),
                **({"int8_rotation": cuda_rotation.value} if cuda_rotation is not None else {}),
                "planned_devices": dict(Counter(map(str, planned.values()))),
                "attempted_devices": dict(attempted),
                "encoder_devices": dict(Counter(succeeded.values())),
                "dense_fallbacks": len(dense_fallbacks),
                "installed_packed_layers": len(succeeded),
                "packed_sha256": digest,
                "encode_seconds": encode_seconds,
                "remainder_seconds": sample.seconds - encode_seconds,
                "cache_hit_seconds": cache_sample.seconds,
            }

        backends = (args.backend,) if args.backend else ("cpu", "cuda")
        samples: dict[str, list[dict]] = {backend: [] for backend in backends}
        expected_digest = None
        for pair in range(-args.warmups, args.pairs):
            for backend in backends if pair % 2 == 0 else reversed(backends):
                sample = run_trial(backend, timed=pair >= 0)
                if pair >= 0:
                    if expected_digest is None:
                        expected_digest = sample["packed_sha256"]
                    elif expected_digest != sample["packed_sha256"]:
                        raise RuntimeError(
                            f"{storage} checkpoint {checkpoint.name}: installed packed bytes differ "
                            f"on {backend} in pair {pair + 1}"
                        )
                    samples[backend].append(sample)
        return {
            "checkpoint": str(checkpoint),
            "storage": storage,
            "cuda_plan": ("candidate" if profile is not None else "production") if "cuda" in samples else None,
            "packed_sha256": expected_digest,
            **summarize(samples),
        }

    try:
        for storage in args.storage or FORMATS:
            emit(benchmark_storage(storage))
    finally:
        cache.shutdown()
        TorchDevice.clear_session_device()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda:0", help="Qualified CUDA device with an explicit index (default: cuda:0)"
    )
    parser.add_argument("--candidate", action="store_true", help="Exercise the experimental discrete CUDA plan")
    parser.add_argument("--output", type=Path, help="Write JSONL to a new file (default: stdout)")
    parser.add_argument("--shape", action="append", metavar="ROWSxCOLS", help="Limit to a listed shape, repeatable")
    parser.add_argument(
        "--distribution", action="append", choices=DISTRIBUTIONS, help="Limit input distributions, repeatable"
    )
    parser.add_argument("--storage", action="append", choices=FORMATS, help="Limit conversion formats, repeatable")
    parser.add_argument("--warmups", type=int, default=1, help="Warm-up pairs per case (default: 1)")
    parser.add_argument(
        "--pairs", type=int, default=5, help="Timed pairs per case, alternating first backend (default: 5)"
    )
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU threads (default: 8)")
    parser.add_argument("--fp8-cutoff", action="store_true", help="Run only the FP8 transfer cutoff sweep")
    parser.add_argument(
        "--checkpoint", type=Path, help="Benchmark the loader and real model cache using this local checkpoint"
    )
    parser.add_argument("--backend", choices=("cpu", "cuda"), help="Measure just this backend with --checkpoint")
    parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=Path(".scratch/agents/10719"),
        help="Parent directory for the temporary fixture",
    )
    args = parser.parse_args(argv)
    if min(args.pairs, args.threads) < 1 or args.warmups < 0:
        parser.error("pairs and threads must be positive, and warmups must be non-negative")
    if args.fp8_cutoff and args.storage and "int8" in args.storage:
        parser.error("--fp8-cutoff only measures fp8_invokeai")
    if args.checkpoint and (args.fp8_cutoff or args.shape or args.distribution):
        parser.error("--checkpoint cannot be combined with synthetic fixture options")
    if args.backend and not args.checkpoint:
        parser.error("--backend requires --checkpoint")
    return args


def run_projection_cases(
    args: argparse.Namespace, device: torch.device, profile: DeviceProfile | None, emit: Callable[[dict], None]
) -> None:
    cases = (
        dict.fromkeys(FP8_CUTOFF_SHAPES, "FP8 cutoff")
        if args.fp8_cutoff
        else {shape: family for family, shapes in PROJECTIONS.items() for shape in shapes} | {BOUNDARY: "Staging bound"}
    )
    shapes = {f"{rows}x{cols}" for rows, cols in cases}
    if args.shape and (unknown := set(args.shape) - shapes):
        raise SystemExit(f"Unknown shapes {sorted(unknown)}. Available: {', '.join(sorted(shapes))}")
    args.fixture_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="dense-weight-conversion-", dir=args.fixture_dir) as directory:
        path = Path(directory) / "input.safetensors"
        for shape, family in cases.items():
            if args.shape and f"{shape[0]}x{shape[1]}" not in args.shape:
                continue
            for distribution in args.distribution or DISTRIBUTIONS:
                write_fixture(path, shape, distribution)
                for storage in args.storage or (("fp8_invokeai",) if args.fp8_cutoff else FORMATS):
                    run_case(
                        path,
                        shape,
                        storage,
                        family,
                        distribution,
                        device,
                        args.warmups,
                        args.pairs,
                        args.fp8_cutoff,
                        profile,
                        emit,
                    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.candidate:
        system, machine = platform.system(), platform.machine()
        x64 = (system == "Linux" and machine == "x86_64") or (system == "Windows" and machine in {"AMD64", "x86_64"})
        if not x64 or (str(torch.__version__), torch.version.cuda, torch.version.hip) != ("2.14.1+cu130", "13.0", None):
            raise SystemExit("--candidate requires x86-64 Linux or Windows with PyTorch 2.14.1+cu130 and CUDA 13.0")
    elif not torch_builds.is_wsl2_rtx3060_build():
        raise SystemExit("This benchmark requires the qualified WSL2 RTX 3060 PyTorch build")

    try:
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as error:
        raise SystemExit("A qualified CUDA device with an explicit index is required") from error
    if (
        device.type != "cuda"
        or device.index is None
        or args.device != str(device)
        or not torch.cuda.is_available()
        or not 0 <= device.index < torch.cuda.device_count()
    ):
        raise SystemExit("A qualified CUDA device with an explicit index is required")
    properties = torch.cuda.get_device_properties(device)
    name = getattr(properties, "name", None)
    capability = getattr(properties, "major", None), getattr(properties, "minor", None)
    total_memory = getattr(properties, "total_memory", None)
    integrated = getattr(properties, "is_integrated", None)
    profile = None
    if args.candidate:
        if (
            not isinstance(name, str)
            or not name.strip()
            or not name.isprintable()
            or name.strip().casefold() in {"unknown", "n/a", "none"}
            or integrated != 0
            or type(total_memory) is not int
            or total_memory < 2**20
            or any(type(part) is not int for part in capability)
            or capability[0] < 8
            or not 0 <= capability[1] <= 9
        ):
            raise SystemExit(
                "--candidate requires a supported discrete NVIDIA GPU with known properties and native BF16"
            )
        sm = 10 * capability[0] + capability[1]
        # A base cubin can run on a higher minor SM within the same major version.
        if not any(
            capability[0] * 10 <= int(arch[3:]) <= sm
            for arch in torch.cuda.get_arch_list()
            if arch.startswith("sm_") and arch[3:].isascii() and arch[3:].isdigit()
        ):
            raise SystemExit(
                "--candidate requires a supported discrete NVIDIA GPU with PyTorch CUDA kernels for its SM"
            )
        profile = name, capability, (total_memory + 2**19) // 2**20

    try:
        stream = args.output.open("x", encoding="utf-8", newline="\n") if args.output else nullcontext(sys.stdout)
    except FileExistsError as error:
        raise SystemExit(f"Benchmark output already exists: {args.output}") from error
    except OSError as error:
        raise SystemExit(f"Cannot create benchmark JSONL at {args.output}: {error}") from error
    with stream as report, redirect_stdout(sys.stderr):

        def emit(data: dict) -> None:
            print(json.dumps(data, ensure_ascii=args.output is None, allow_nan=False), file=report, flush=True)

        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        emit(
            {
                "benchmark_mode": "candidate" if args.candidate else "wsl2-rtx3060",
                "platform": platform.platform(),
                "cpu": platform.processor(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "driver": driver_version(),
                "device": str(device),
                "gpu": {
                    "name": name,
                    "capability": capability,
                    "total_memory_bytes": total_memory,
                    "is_integrated": bool(integrated) if integrated is not None else None,
                },
                "threads": args.threads,
                "warmups": args.warmups,
                "pairs": args.pairs,
            }
        )
        runner = run_checkpoint if args.checkpoint else run_projection_cases
        runner(args, device, profile, emit)


if __name__ == "__main__":
    main()
