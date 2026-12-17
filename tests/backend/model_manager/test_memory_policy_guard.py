"""Check common direct policy access and model moves in model consumers.

This name-based source guard cannot prove policy ownership or catch every spelling. Aliased policy access and
variable device maps can escape its patterns. Consumers may also schedule allocator flushes through
``MemoryManager.reclaim_unused_memory()``, and the guard does not enforce which consumer requests them.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.platform_independent

# Paths relative to invokeai/. The cache, loaded handles and capacity/device utilities own
# these decisions. Probes and diagnostics sample the physical counters directly.
_NON_CONSUMERS = (
    "backend/model_manager/load/model_cache/",
    "backend/model_manager/load/load_base.py",
    "backend/model_manager/load/memory_snapshot.py",
    "backend/model_manager/memory_capacity.py",
    "backend/util/devices.py",
    "backend/util/level_zero.py",
    "backend/util/wddm.py",
    "backend/util/weight_transfer.py",
    "backend/util/vae_decode_diagnostics.py",
    "backend/working_memory/counters.py",
    "backend/working_memory/fingerprint.py",
    "backend/working_memory/measurement.py",
    "backend/working_memory/probe.py",
    # Standalone scripts and upstream pipelines outside Invoke's inference path.
    "backend/quantization/scripts/",
    "backend/hidiffusion/hidiffusion.py",
    "backend/pid/_src/inference/pipeline_registry.py",
    "backend/pid/_src/models/pixeldit_model.py",
    "backend/image_util/normal_bae/nets/submodules/efficientnet_repo/validate.py",
)

_DIRECT_POLICY = {
    # Cache configuration and budgets.
    "max_cache_ram_gb",
    "max_cache_vram_gb",
    "reserve_vram_gb",
    "device_working_mem_gb",
    "enable_partial_loading",
    "keep_ram_copy_of_weights",
    "async_weight_streaming",
    "offload_on_architecture_switch",
    "offload_text_encoders_to_idle_gpus",
    "clear_vram_after_session",
    "_enable_partial_loading",
    "_keep_ram_copy_of_weights",
    "_max_vram_cache_size_gb",
    "_execution_device_working_mem_gb",
    "_reserve_vram_gb",
    "_ram_budget",
    "ram_cache_size_bytes",
    "local_ram_cache_size_bytes",
    "working_memory_floor_bytes",
    "device_reserve_bytes",
    # Physical topology, headroom and allocator control.
    "device_is_integrated",
    "device_is_integrated_cuda",
    "device_has_dedicated_vram",
    "xpu_device_is_integrated",
    "is_integrated",
    "total_memory",
    "virtual_memory",
    "memory_available_to_process",
    "host_memory_available",
    "_host_memory_available",
    "integrated_cuda_memory_limits",
    "integrated_cuda_memory_free",
    "integrated_cuda_free",
    "mem_get_info",
    "cuda_mem_get_info",
    "xpu_mem_get_info",
    "xpu_memory_info",
    "local_video_memory",
    "video_memory_budget",
    "windows_cuda_free_bytes",
    "untiled_decode_limit_bytes",
    "memory_allocated",
    "memory_reserved",
    "memory_stats",
    "driver_allocated_memory",
    "current_allocated_memory",
    "recommended_max_memory",
    "empty_cache",
    "flush_deferred_empty_cache",
    "force_real_empty_cache",
    # Bypassing construction admission or placing weights through cache internals.
    "make_room",
    "make_room_in_vram",
    "make_room_in_vram_with_write_lock",
    "host_admission_applies",
    "_cache_record",
    "cached_model",
    "_get_vram_available",
    "_get_ram_available",
    "_get_physical_vram_available",
    "_move_model_to_ram",
    "_move_model_to_vram",
    "_offload_unlocked_models",
    "placement_policy",
    "load_locked_model",
    "partial_load_to_vram",
    "partial_load_to_vram_chunk",
    "partial_unload_from_vram",
    "full_load_to_vram",
    "full_unload_from_vram",
    "enable_model_cpu_offload",
    "enable_sequential_cpu_offload",
}


_MODELS = {"model", "vae", "unet", "transformer", "encoder", "text_encoder", "decoder", "controlnet", "pipeline", "net"}


def _name(expr: ast.expr) -> str:
    return expr.id if isinstance(expr, ast.Name) else getattr(expr, "attr", "")


def _moves_model(call: ast.Call, transfer: bool) -> bool:
    """Recognize common model receivers and explicit device arguments without banning tensor or dtype conversions."""
    if not isinstance(call.func, ast.Attribute) or call.func.attr not in {"to", "to_empty", "cuda", "cpu", "xpu"}:
        return False
    name = _name(call.func.value)
    if name not in _MODELS and not name.endswith("_model"):
        return False
    if call.func.attr != "to":
        return True
    target = next((kw.value for kw in call.keywords if kw.arg == "device"), None)
    if target is None:
        if not call.args:
            return False
        target = call.args[0]
        if isinstance(target, ast.Constant):
            return isinstance(target.value, str)
        if not _name(target.func if isinstance(target, ast.Call) else target).endswith("device"):
            return False
    return not (transfer and _name(target) == "device")


def _violations(source: str, path: str = "<example>") -> list[str]:
    found = []
    transfers = set()
    for node in ast.walk(ast.parse(source, filename=path)):
        # Transfer implementations forward the caller's device. Still check their budgets and allocator access.
        if isinstance(node, ast.FunctionDef) and (
            node.name == "to"
            or (path == "backend/ideogram4/quantized_loading.py" and node.name == "load_fp8_state_dict")
        ):
            transfers.update(ast.walk(node))
        elif isinstance(node, ast.Attribute) and node.attr in _DIRECT_POLICY:
            found.append(f"{node.lineno}: {node.attr}")
        elif isinstance(node, ast.ImportFrom):
            found.extend(f"{node.lineno}: {item.name}" for item in node.names if item.name in _DIRECT_POLICY)
        elif isinstance(node, ast.keyword) and node.arg == "device_map" and isinstance(node.value, ast.Constant):
            if node.value.value == "auto":
                found.append(f"{node.lineno}: device_map='auto'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
                key = node.args[1]
                if isinstance(key, ast.Constant) and key.value in _DIRECT_POLICY:
                    found.append(f"{node.lineno}: {key.value}")
            elif _moves_model(node, node in transfers):
                found.append(f"{node.lineno}: {ast.unparse(node)}")
    return found


def test_consumers_delegate_memory_policy() -> None:
    package = Path(__file__).resolve().parents[3] / "invokeai"
    violations = []
    for root in (package / "app/invocations", package / "backend"):
        for path in sorted(root.rglob("*.py")):
            relative = path.relative_to(package).as_posix()
            if relative.startswith(_NON_CONSUMERS):
                continue
            violations.extend(
                f"invokeai/{relative}:{v}" for v in _violations(path.read_text(encoding="utf-8"), relative)
            )
    assert not violations, "Use the model handle, memory manager or memory_capacity instead:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "source",
    [
        "if context.config.get().max_cache_vram_gb is None: pass",
        'getattr(config, "device_working_mem_gb", 3)',
        "from invokeai.backend.util.devices import device_is_integrated_cuda as integrated",
        "torch.cuda.get_device_properties(device).total_memory",
        "TorchDevice.cuda_mem_get_info(device)",
        "torch.xpu.empty_cache()",
        "reserve = self._ram_cache.make_room",
        "handle._cache_record.cached_model.partial_load_to_vram(size)",
        "model.to(device)",
        'handle.model.to(device="cuda")',
        "transformer.cpu()",
        'def to(self, device): self.model.to("cuda")',
        'Model.from_pretrained(path, device_map="auto")',
    ],
)
def test_guard_rejects_direct_memory_policy(source: str) -> None:
    assert _violations(source)


def test_guard_allows_inference_and_transfer_mechanisms() -> None:
    assert not _violations("""
device = TorchDevice.choose_torch_device()
if device.type == "cuda" and torch.cuda.get_device_properties(device).major >= 8:
    dtype = TorchDevice.choose_torch_dtype(device)
cache.memory_manager.admit_construction(size)
Model.from_pretrained(path, device_map={"": device})
with handle.model_on_device(working_memory=estimate, max_resident_bytes=target) as (_, model):
    model.to(dtype=dtype)
    model.to(torch.bfloat16)
    model(latents.to(device=handle.compute_device))

def to(self, device):
    self.model.to(device)
""")
