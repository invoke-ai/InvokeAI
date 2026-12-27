"""Text encoder nodes leave locking, reserving and patching to `invokeai.backend.text_encoder`.

A node that does it by hand compiles and runs, and then lacks one of the steps: reading the device off the weights,
or forgetting a transient or sidecar patching. So a node may neither lock an encoder nor import what the steps are
made of. Modelled on tests/backend/architectures/test_layering.py: one assertion
listing every violation, and self-tests proving the checker catches things.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.platform_independent

REPO_ROOT = Path(__file__).parents[3]
NODES_DIR = "invokeai/app/invocations/text_encoder"

# Second models a node locks itself, beside the encoder: they are not text encoders.
OWN_LOCKS = {
    (f"{NODES_DIR}/krea2_text_encoder.py", "vision_info"),
    (f"{NODES_DIR}/qwen_image_2_1_text_encoder.py", "tower_info"),
    (f"{NODES_DIR}/ltx2_text_encoder.py", "connectors_info"),
}

# The names the helper owns, and the module each one comes from.
OWNED = {
    "get_effective_device": "invokeai.backend.model_manager.load.model_cache.utils",
    "peak_dequant_transient_bytes": "invokeai.backend.quantization.dequantizing_linear",
    "requires_sidecar_patching": "invokeai.backend.quantization.dequantizing_linear",
    "peak_fp8_cast_transient_bytes": "invokeai.backend.util.fp8",
    "LayerPatcher": "invokeai.backend.patches.layer_patcher",
    "peak_ggml_linear_dequant_transient_bytes": "invokeai.backend.quantization.gguf.ggml_tensor",
    "transient_bytes": "invokeai.backend.working_memory.sidecar_residual",
}
# The BitsAndBytes encoder bypasses the model cache, so there is no lock for the helper to take.
EXCEPTIONS = {(f"{NODES_DIR}/qwen_image_text_encoder.py", "LayerPatcher")}


def _is_load(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func) == "context.models.load"


def _hand_locks(path: str, tree: ast.Module) -> list[str]:
    """Locks a node takes itself: `.model_on_device`, or a loaded handle used as a context manager. A handle is what
    `context.models.load` returns, or by convention a name ending in `_info`. Also `.model` right on the load: nothing
    holds that handle, so later loads may evict the model it names."""
    handles = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and _is_load(node.value)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "model_on_device":
            if (path, ast.unparse(node.value)) not in OWN_LOCKS:
                found.append(f"{path}:{node.lineno}: {ast.unparse(node)}")
        elif isinstance(node, ast.Attribute) and node.attr == "model" and _is_load(node.value):
            found.append(f"{path}:{node.lineno}: {ast.unparse(node)}, with no handle kept")
        elif isinstance(node, ast.withitem):
            expr = node.context_expr
            if _is_load(expr) or (isinstance(expr, ast.Name) and (expr.id in handles or expr.id.endswith("_info"))):
                found.append(f"{path}:{expr.lineno}: with {ast.unparse(expr)}")
    return found


def _violations(path: str, source: str) -> list[str]:
    """Hand-taken locks, owned names imported by name, and imports of a whole module that holds one."""
    tree = ast.parse(source)
    modules = set(OWNED.values())
    found = _hand_locks(path, tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(f"{path}: import {alias.name}" for alias in node.names if alias.name in modules)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                found.append(f"{path}: relative import")
                continue
            for alias in node.names:
                name = alias.name
                if name in OWNED or (name == "*" and node.module in modules):
                    if (path, name) not in EXCEPTIONS:
                        found.append(f"{path}: {name} from {node.module}")
                elif f"{node.module}.{name}" in modules:
                    found.append(f"{path}: module {node.module}.{name}")
    return found


def test_encoder_nodes_leave_the_prologue_to_the_helper() -> None:
    nodes = sorted((REPO_ROOT / NODES_DIR).rglob("*.py"))
    assert len(nodes) > 10, "the encoder nodes moved; point this test at them"
    violations = [
        violation
        for node in nodes
        for violation in _violations(node.relative_to(REPO_ROOT).as_posix(), node.read_text(encoding="utf-8"))
    ]
    assert violations == []


@pytest.mark.parametrize(("name", "module"), OWNED.items())
def test_the_owned_names_exist_where_the_rule_says(name: str, module: str) -> None:
    source = (REPO_ROOT / f"{module.replace('.', '/')}.py").read_text(encoding="utf-8")
    assert any(getattr(node, "name", None) == name for node in ast.parse(source).body)


@pytest.mark.parametrize(
    "source",
    [
        "from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec",
        "from invokeai.backend.text_encoder import LayerPatcher",
        "from invokeai.backend.util.fp8 import peak_fp8_cast_transient_bytes as cast_bytes",
        "from invokeai.backend.quantization.gguf.ggml_tensor import peak_ggml_linear_dequant_transient_bytes",
        "from invokeai.backend.working_memory.sidecar_residual import transient_bytes",
        "from invokeai.backend.patches import layer_patcher",
        "import invokeai.backend.quantization.dequantizing_linear",
        "from invokeai.backend.model_manager.load.model_cache.utils import *",
        "from ..util import devices",
        "def f():\n    from invokeai.backend.model_manager.load.model_cache.utils import get_effective_device",
    ],
)
def test_the_checker_catches(source: str) -> None:
    assert _violations(f"{NODES_DIR}/some_text_encoder.py", source)


def test_the_checker_allows_the_patch_spec_and_the_named_exception_only() -> None:
    assert not _violations(f"{NODES_DIR}/a.py", "from invokeai.backend.patches.layer_patcher import PatchSpec")
    bnb = f"{NODES_DIR}/qwen_image_text_encoder.py"
    assert not _violations(bnb, "from invokeai.backend.patches.layer_patcher import LayerPatcher")
    assert _violations(bnb, "from invokeai.backend.quantization.dequantizing_linear import requires_sidecar_patching")


@pytest.mark.parametrize(
    "source",
    [
        # How ERNIE-Image locked its encoder.
        "with ExitStack() as stack:\n    stack.enter_context(text_encoder_info.model_on_device(working_mem_bytes=n))",
        "with text_encoder_info.model_on_device() as (_, encoder):\n    pass",
        "context.models.load(self.encoder).model_on_device()",
        "with tokenizer_info as tokenizer:\n    pass",
        "handle = context.models.load(self.encoder)\nwith handle as encoder:\n    pass",
        "with context.models.load(self.encoder) as encoder:\n    pass",
        "tokenizer = context.models.load(self.encoder.tokenizer).model",
    ],
)
def test_the_checker_catches_a_handle_used_by_hand(source: str) -> None:
    assert _violations(f"{NODES_DIR}/some_text_encoder.py", source)


@pytest.mark.parametrize(("path", "handle"), sorted(OWN_LOCKS))
def test_a_named_second_model_may_be_locked_only_by_its_node(path: str, handle: str) -> None:
    source = f"with {handle}.model_on_device() as (_, model):\n    pass"
    assert not _violations(path, source)
    assert _violations(f"{NODES_DIR}/some_text_encoder.py", source)
