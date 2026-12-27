"""scripts/check_platform_locks.py must reject the lockfile shapes that `uv lock --locked` accepts.

The fixtures are minimal synthetic lockfiles: the conflicting extras (`cuda`, `cpu`), the torch packages
and a handful of closure packages, written in uv's real encoding (per-extra `extra-8-invokeai-<extra>`
marker tokens, percent-encoded `+` in WHL-index URLs), plus the x64 no-extra/test-only edges the x64
torch-pair guard reads. The repo lockfile itself is checked last, as CI does.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "check_platform_locks.py"

spec = importlib.util.spec_from_file_location("check_platform_locks", SCRIPT)
assert spec is not None and spec.loader is not None
check_platform_locks = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = check_platform_locks
spec.loader.exec_module(check_platform_locks)

NVIDIA = check_platform_locks.NVIDIA_WIN_ARM64_REGISTRY
PYPI = "https://pypi.org/simple"
CU130 = "https://download.pytorch.org/whl/cu130"
SELF_BUILT = "https://github.com/invoke-ai/InvokeAI/releases/download/win-arm64-wheels-v1/index.html"
WIN_ARM = "platform_machine == 'ARM64' and sys_platform == 'win32'"
NOT_WIN_ARM = "(platform_machine != 'ARM64' or sys_platform != 'win32')"
AARCH64 = "platform_machine == 'aarch64' and sys_platform == 'linux'"
NOT_AARCH64 = "(platform_machine != 'aarch64' or sys_platform != 'linux')"
LINUX_X64 = "platform_machine == 'x86_64' and sys_platform == 'linux'"
WIN_X64 = "platform_machine != 'ARM64' and sys_platform == 'win32'"
CUDA = "extra == 'extra-8-invokeai-cuda'"
NOT_CUDA = "extra != 'extra-8-invokeai-cuda'"
NO_BACKEND_EXTRA = (
    "extra != 'extra-8-invokeai-cpu' and extra != 'extra-8-invokeai-cuda' "
    "and extra != 'extra-8-invokeai-rocm' and extra != 'extra-8-invokeai-xpu'"
)
# The CUDA extra's pinned pair from the cu130 index.
TORCH_CUDA_VERSION = "2.14.1+cu130"
TORCHVISION_CUDA_VERSION = "0.29.1+cu130"
# The pair the CUDA extra used to pin; a lock still carrying it must now be rejected.
PREVIOUS_TORCH_CUDA_VERSION = "2.13.0+cu130"
PREVIOUS_TORCHVISION_CUDA_VERSION = "0.28.0+cu130"
# Windows ARM64 keeps NVIDIA's build; the checker pins these versions too.
WIN_ARM_TORCH_VERSION = "2.14.0+cu134"
WIN_ARM_TORCHVISION_VERSION = "0.29.0+cu134"
# The x64 no-extra/test-only pair the CI x64 lanes vouch for; check_platform_locks.py's x64 guard
# fails CI if the lock's x64 resolutions leave it.
X64_TORCH_VERSION = "2.13.0"
X64_TORCHVISION_VERSION = "0.28.0"


def wheel(name: str, version: str, tag: str, registry: str) -> str:
    return f'{{ url = "{registry}/{name}-{version.replace("+", "%2B")}-{tag}.whl", hash = "sha256:0" }}'


def package(
    name: str,
    version: str,
    registry: str,
    wheels: list[str],
    deps: list[str] = (),
    extras: dict[str, list[str]] | None = None,
    sdist: bool = False,
) -> str:
    dep_lines = "\n".join(f"    {d}," for d in deps)
    text = f'''
[[package]]
name = "{name}"
version = "{version}"
source = {{ registry = "{registry}" }}
dependencies = [
{dep_lines}
]
'''
    if sdist:
        text += f'sdist = {{ url = "{registry}/{name}-{version}.tar.gz", hash = "sha256:0" }}\n'
    text += "wheels = [\n" + "\n".join("    " + w + "," for w in wheels) + "\n]\n"
    if extras:
        text += "\n[package.optional-dependencies]\n"
        for extra, edges in extras.items():
            text += f"{extra} = [\n" + "\n".join("    " + e + "," for e in edges) + "\n]\n"
    return text


def dep(
    name: str,
    version: str | None = None,
    registry: str | None = None,
    marker: str | None = None,
    extra: list[str] | None = None,
) -> str:
    parts = [f'name = "{name}"']
    if extra:
        parts.append("extra = [" + ", ".join(f'"{e}"' for e in extra) + "]")
    if version:
        parts.append(f'version = "{version}"')
    if registry:
        parts.append(f'source = {{ registry = "{registry}" }}')
    if marker:
        parts.append(f'marker = "{marker}"')
    return "{ " + ", ".join(parts) + " }"


def make_lock(
    *,
    win_arm_torch_registry: str = NVIDIA,
    win_arm_torch_tag: str = "cp312-cp312-win_arm64",
    win_arm_torch_version: str = WIN_ARM_TORCH_VERSION,
    win_arm_torchvision_version: str = WIN_ARM_TORCHVISION_VERSION,
    win_arm_torch_duplicate: str | None = None,
    aarch64_torch_tag: str = "cp312-cp312-manylinux_2_28_aarch64",
    aarch64_torchvision_tag: str = "cp312-cp312-manylinux_2_28_aarch64",
    aarch64_cpu_torch_version: str = "2.7.1",
    aarch64_cpu_torchvision_version: str = "0.22.1",
    aarch64_cpu_registry: str = PYPI,
    aarch64_cuda_torch_version: str = TORCH_CUDA_VERSION,
    aarch64_cuda_torchvision_version: str = TORCHVISION_CUDA_VERSION,
    aarch64_cuda_registry: str = CU130,
    aarch64_cuda_torch_tag: str = "cp312-cp312-manylinux_2_28_aarch64",
    aarch64_cuda_torchvision_tag: str = "cp312-cp312-manylinux_2_28_aarch64",
    x64_cuda_torch_tag: str = "cp312-cp312-manylinux_2_28_x86_64",
    x64_cuda_torchvision_tag: str = "cp312-cp312-manylinux_2_28_x86_64",
    win_x64_cuda_torch_tag: str = "cp312-cp312-win_amd64",
    win_x64_cuda_torchvision_tag: str = "cp312-cp312-win_amd64",
    extra_cuda_torch_edge: str | None = None,
    x64_torch_version: str = X64_TORCH_VERSION,
    x64_torchvision_version: str = X64_TORCHVISION_VERSION,
    x64_torch_registry: str = PYPI,
    closure_tag: str = "cp312-abi3-win_arm64",
    test_extra_tag: str = "cp312-cp312-win_arm64",
    unresolved_edge: bool = False,
    transitive_tag: str = "cp312-cp312-win_arm64",
    extra_dep_tag: str = "cp312-cp312-win_arm64",
    sdist_only: str | None = None,
    cpu_extra_aarch64_torch: bool = True,
    test_extra_torch_version: str | None = None,
    drop_test_extra: bool = False,
) -> str:
    # The x64 no-extra/test-only edge, spelled like the real lock's: the two x64 platforms, with no
    # backend extra selected (the `test` extra is not a backend extra, so it matches too).
    x64_edge_marker = f"({LINUX_X64} and {NO_BACKEND_EXTRA}) or ({WIN_X64} and {NO_BACKEND_EXTRA})"
    base_torch = [
        # aarch64's base fallback: no extra and every non-cuda extra resolve this PyPI pair there
        dep("torch", aarch64_cpu_torch_version, aarch64_cpu_registry, f"{AARCH64} and {NOT_CUDA}"),
        # the cu130 CUDA pins: Linux (x86_64 and aarch64) and Windows x64
        dep(
            "torch",
            aarch64_cuda_torch_version,
            aarch64_cuda_registry,
            f"({AARCH64} and {CUDA}) or ({NOT_AARCH64} and {NOT_WIN_ARM} and {CUDA})",
        ),
        # Windows on ARM64: NVIDIA's build, with or without an extra
        dep("torch", win_arm_torch_version, win_arm_torch_registry, WIN_ARM),
        dep("torch", x64_torch_version, x64_torch_registry, x64_edge_marker),
        dep(
            "torchvision",
            aarch64_cpu_torchvision_version,
            aarch64_cpu_registry,
            f"{AARCH64} and {NOT_CUDA}",
        ),
        dep(
            "torchvision",
            aarch64_cuda_torchvision_version,
            aarch64_cuda_registry,
            f"({AARCH64} and {CUDA}) or ({NOT_AARCH64} and {NOT_WIN_ARM} and {CUDA})",
        ),
        dep("torchvision", win_arm_torchvision_version, win_arm_torch_registry, WIN_ARM),
        dep("torchvision", x64_torchvision_version, x64_torch_registry, x64_edge_marker),
    ]
    # A second aarch64-cuda torch edge: two distinct packages resolving for one environment.
    if extra_cuda_torch_edge:
        base_torch.append(dep("torch", extra_cuda_torch_edge, CU130, f"{AARCH64} and {CUDA}"))
    # A second NVIDIA torch for win_arm64: same registry and wheels, only the exactly-one rule catches it.
    if win_arm_torch_duplicate:
        base_torch.append(dep("torch", win_arm_torch_duplicate, win_arm_torch_registry, WIN_ARM))
    # The aarch64 fallback pins are the PyPI edges; without them the extra leans on the base's torch alone.
    cpu_torch = base_torch if cpu_extra_aarch64_torch else [d for d in base_torch if PYPI not in d]
    # `test` is not a conflicting extra; dropping its whole section is what a lock without it looks like.
    test_section = ""
    if not drop_test_extra:
        test_section = f"""test = [
    {dep("pytest-timeout")},
{("    " + dep("ghost", "9.9", PYPI) + ",") if unresolved_edge else ""}
{("    " + dep("torch", test_extra_torch_version, PYPI, f"({LINUX_X64} or {WIN_X64})") + ",") if test_extra_torch_version else ""}
]
"""
    return f"""
version = 1
requires-python = ">=3.12, <3.13"
supported-markers = [
    "sys_platform == 'win32' or sys_platform == 'darwin' or (sys_platform == 'linux' and (platform_machine == 'x86_64' or platform_machine == 'aarch64'))",
]
conflicts = [[
    {{ package = "invokeai", extra = "cuda" }},
    {{ package = "invokeai", extra = "cpu" }},
]]

[[package]]
name = "invokeai"
source = {{ editable = "." }}
dependencies = [
    {dep("numpy")},
    {dep("transformers")},
    {dep("imageio", extra=["ffmpeg"])},
    {dep("imageio")},
{("    " + dep(sdist_only) + ",") if sdist_only else ""}
    {dep("blake3", "1.0.9", SELF_BUILT, WIN_ARM)},
    {dep("blake3", "1.0.9", PYPI, NOT_WIN_ARM)},
{chr(10).join("    " + d + "," for d in base_torch)}
]

[package.optional-dependencies]
cuda = [
{chr(10).join("    " + d + "," for d in base_torch)}
]
cpu = [
{chr(10).join("    " + d + "," for d in cpu_torch)}
]
{test_section}
{package("pytest-timeout", "2.4.0", PYPI, [wheel("pytest_timeout", "2.4.0", test_extra_tag, PYPI)])}
{package("numpy", "2.3.5", PYPI, [wheel("numpy", "2.3.5", "cp312-cp312-win_arm64", PYPI), wheel("numpy", "2.3.5", "cp312-cp312-manylinux_2_28_aarch64", PYPI)])}
{package("transformers", "5.6.0", PYPI, [wheel("transformers", "5.6.0", "py3-none-any", PYPI)], deps=[dep("tokenizers")])}
{package("tokenizers", "0.22.2", PYPI, [wheel("tokenizers", "0.22.2", transitive_tag, PYPI)])}
{package("imageio", "2.37.4", PYPI, [wheel("imageio", "2.37.4", "py3-none-any", PYPI)], deps=[dep("pillow")], extras={"ffmpeg": [dep("imageio-ffmpeg"), dep("av")]})}
{package("pillow", "12.2.0", PYPI, [wheel("pillow", "12.2.0", "cp312-cp312-win_arm64", PYPI)])}
{package("av", "18.1.0", PYPI, [wheel("av", "18.1.0", extra_dep_tag, PYPI)])}
{package("imageio-ffmpeg", "0.6.0", PYPI, [], sdist=True)}
{package(sdist_only, "1.0", PYPI, [], sdist=True) if sdist_only else ""}
{package("blake3", "1.0.9", SELF_BUILT, [wheel("blake3", "1.0.9", closure_tag, SELF_BUILT)])}
{package("blake3", "1.0.9", PYPI, [wheel("blake3", "1.0.9", "cp312-cp312-win_amd64", PYPI)])}
{package("torch", aarch64_cpu_torch_version, aarch64_cpu_registry, [wheel("torch", aarch64_cpu_torch_version, aarch64_torch_tag, aarch64_cpu_registry)])}
{package("torch", aarch64_cuda_torch_version, aarch64_cuda_registry, [wheel("torch", aarch64_cuda_torch_version, aarch64_cuda_torch_tag, aarch64_cuda_registry), wheel("torch", aarch64_cuda_torch_version, x64_cuda_torch_tag, aarch64_cuda_registry), wheel("torch", aarch64_cuda_torch_version, win_x64_cuda_torch_tag, aarch64_cuda_registry)])}
{package("torch", win_arm_torch_version, win_arm_torch_registry, [wheel("torch", win_arm_torch_version, win_arm_torch_tag, win_arm_torch_registry)])}
{package("torch", x64_torch_version, x64_torch_registry, [wheel("torch", x64_torch_version, "cp312-cp312-manylinux_2_28_x86_64", x64_torch_registry), wheel("torch", x64_torch_version, "cp312-cp312-win_amd64", x64_torch_registry)])}
{package("torch", extra_cuda_torch_edge, CU130, [wheel("torch", extra_cuda_torch_edge, aarch64_cuda_torch_tag, CU130)]) if extra_cuda_torch_edge else ""}
{package("torch", win_arm_torch_duplicate, win_arm_torch_registry, [wheel("torch", win_arm_torch_duplicate, win_arm_torch_tag, win_arm_torch_registry)]) if win_arm_torch_duplicate else ""}
{package("torch", test_extra_torch_version, PYPI, [wheel("torch", test_extra_torch_version, "cp312-cp312-manylinux_2_28_x86_64", PYPI)]) if test_extra_torch_version else ""}
{package("torchvision", aarch64_cpu_torchvision_version, aarch64_cpu_registry, [wheel("torchvision", aarch64_cpu_torchvision_version, aarch64_torchvision_tag, aarch64_cpu_registry)])}
{package("torchvision", aarch64_cuda_torchvision_version, aarch64_cuda_registry, [wheel("torchvision", aarch64_cuda_torchvision_version, aarch64_cuda_torchvision_tag, aarch64_cuda_registry), wheel("torchvision", aarch64_cuda_torchvision_version, x64_cuda_torchvision_tag, aarch64_cuda_registry), wheel("torchvision", aarch64_cuda_torchvision_version, win_x64_cuda_torchvision_tag, aarch64_cuda_registry)])}
{package("torchvision", win_arm_torchvision_version, win_arm_torch_registry, [wheel("torchvision", win_arm_torchvision_version, win_arm_torch_tag, win_arm_torch_registry)])}
{package("torchvision", x64_torchvision_version, x64_torch_registry, [wheel("torchvision", x64_torchvision_version, "cp312-cp312-manylinux_2_28_x86_64", x64_torch_registry), wheel("torchvision", x64_torchvision_version, "cp312-cp312-win_amd64", x64_torch_registry)])}
"""


def run(tmp_path: Path, text: str, *platforms: str) -> int:
    lock = tmp_path / "uv.lock"
    lock.write_text(text)
    args = [str(lock)]
    for platform in platforms:
        args += ["--platform", platform]
    return check_platform_locks.main(args)


def test_well_formed_lock_passes_both_platforms(tmp_path: Path):
    assert run(tmp_path, make_lock()) == 0


def test_win_arm64_torch_from_the_wrong_registry_fails(tmp_path: Path):
    """The NVIDIA index is the only source of a win_arm64 CUDA torch; a PyPI-sourced torch means the
    sources markers were lost even if a wheel happened to match."""
    assert run(tmp_path, make_lock(win_arm_torch_registry=PYPI), "win_arm64") == 1


def test_win_arm64_torch_without_arm64_wheel_fails(tmp_path: Path):
    assert run(tmp_path, make_lock(win_arm_torch_tag="cp312-cp312-win_amd64"), "win_arm64") == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"win_arm_torch_version": "2.14.1+cu134"},
        {"win_arm_torchvision_version": "0.29.1+cu134"},
    ],
    ids=["torch", "torchvision"],
)
def test_win_arm64_torch_version_must_not_move(tmp_path: Path, kwargs: dict):
    """Windows ARM64 keeps NVIDIA 2.14.0+cu134 / 0.29.0+cu134. The registry and wheel checks
    above do not catch a version move on the same index, so the checker pins the versions too."""
    assert run(tmp_path, make_lock(**kwargs), "win_arm64") == 1


def test_win_arm64_closure_package_without_arm64_wheel_fails(tmp_path: Path):
    """uv locks a package that has an sdist even when it has no ARM64 wheel; the closure walk is what
    catches it."""
    assert run(tmp_path, make_lock(closure_tag="cp312-abi3-win_amd64"), "win_arm64") == 1
    # The same lock is still fine for aarch64, whose closure is not checked.
    assert run(tmp_path, make_lock(closure_tag="cp312-abi3-win_amd64"), "aarch64") == 0


def test_win_arm64_transitive_package_without_arm64_wheel_fails(tmp_path: Path):
    """The walk must follow a package's own dependencies, not just the root's edges."""
    assert run(tmp_path, make_lock(transitive_tag="cp312-cp312-win_amd64"), "win_arm64") == 1


def test_win_arm64_package_reached_through_an_extra_without_arm64_wheel_fails(tmp_path: Path):
    """`imageio[ffmpeg]`-style edges add the extra's dependencies to the closure, also when the same package was
    already reached through a plain edge (the fixture lists both, plain edge walked first)."""
    assert run(tmp_path, make_lock(extra_dep_tag="cp312-cp312-win_amd64"), "win_arm64") == 1


def test_win_arm64_test_extra_closure_is_checked(tmp_path: Path):
    """The CI lane installs `--extra test`, so a test-only dependency without an ARM64 wheel breaks it."""
    assert run(tmp_path, make_lock(test_extra_tag="cp312-cp312-win_amd64"), "win_arm64") == 1


def test_win_arm64_edge_naming_no_lock_package_fails(tmp_path: Path):
    """An edge the lock cannot resolve must be reported, not dropped from the closure."""
    assert run(tmp_path, make_lock(unresolved_edge=True), "win_arm64") == 1


def test_win_arm64_sdist_only_package_fails_unless_allow_listed(tmp_path: Path):
    """imageio-ffmpeg is allow-listed (pure sdist); any other wheel-less package is a build on the user's machine."""
    assert run(tmp_path, make_lock(), "win_arm64") == 0
    assert run(tmp_path, make_lock(sdist_only="some-native-package"), "win_arm64") == 1


def test_aarch64_torchvision_without_aarch64_wheel_fails(tmp_path: Path):
    assert run(tmp_path, make_lock(aarch64_torchvision_tag="cp312-cp312-manylinux_2_28_x86_64"), "aarch64") == 1


def test_aarch64_cuda_uses_the_pinned_torch_pair_and_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert run(tmp_path, make_lock(), "aarch64") == 0
    output = capsys.readouterr().out
    assert f"torch=={TORCH_CUDA_VERSION} from {CU130}" in output
    assert f"torchvision=={TORCHVISION_CUDA_VERSION} from {CU130}" in output
    assert "torch==2.7.1 from https://pypi.org/simple" in output
    assert "torchvision==0.22.1 from https://pypi.org/simple" in output


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aarch64_cuda_torch_version": "2.12.0+cu130"},
        {"aarch64_cuda_torchvision_version": "0.27.0+cu130"},
        {"aarch64_cuda_registry": PYPI},
    ],
    ids=["torch-version", "torchvision-version", "registry"],
)
def test_aarch64_cuda_wrong_version_or_registry_fails(tmp_path: Path, kwargs: dict):
    assert run(tmp_path, make_lock(**kwargs), "aarch64") == 1


def test_aarch64_cuda_rejects_the_previous_pair(tmp_path: Path):
    """The CUDA extra moved to torch 2.14.1 / torchvision 0.29.1; a lock still carrying the previous
    pair from the same index is what the checker exists to catch -- `uv lock --locked` cannot."""
    assert (
        run(
            tmp_path,
            make_lock(
                aarch64_cuda_torch_version=PREVIOUS_TORCH_CUDA_VERSION,
                aarch64_cuda_torchvision_version=PREVIOUS_TORCHVISION_CUDA_VERSION,
            ),
            "aarch64",
        )
        == 1
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aarch64_cuda_torch_tag": "cp312-cp312-manylinux_2_28_x86_64"},
        {"aarch64_cuda_torchvision_tag": "cp312-cp312-manylinux_2_28_x86_64"},
    ],
    ids=["torch", "torchvision"],
)
def test_aarch64_cuda_package_without_arm64_wheel_fails(tmp_path: Path, kwargs: dict):
    assert run(tmp_path, make_lock(**kwargs), "aarch64") == 1


def test_aarch64_cpu_wrong_registry_fails(tmp_path: Path):
    assert run(tmp_path, make_lock(aarch64_cpu_registry=CU130), "aarch64") == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aarch64_cpu_torch_version": "2.8.0"},
        {"aarch64_cpu_torchvision_version": "0.23.0"},
    ],
    ids=["torch", "torchvision"],
)
def test_aarch64_cpu_wrong_fallback_version_fails(tmp_path: Path, kwargs: dict):
    assert run(tmp_path, make_lock(**kwargs), "aarch64") == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aarch64_torch_tag": "cp312-cp312-manylinux_2_28_x86_64"},
        {"aarch64_torchvision_tag": "cp312-cp312-manylinux_2_28_x86_64"},
    ],
    ids=["torch", "torchvision"],
)
def test_aarch64_cpu_package_without_arm64_wheel_fails(tmp_path: Path, kwargs: dict):
    assert run(tmp_path, make_lock(**kwargs), "aarch64") == 1


def test_aarch64_extra_without_its_own_fallback_pin_fails(tmp_path: Path):
    """The base dependencies resolve a torch on aarch64 too; that must not stand in for the extra's own pin."""
    assert run(tmp_path, make_lock(cpu_extra_aarch64_torch=False), "aarch64") == 1
    # win_arm64 takes its torch from the base and the extra alike, so the same lock is fine there.
    assert run(tmp_path, make_lock(cpu_extra_aarch64_torch=False), "win_arm64") == 0


@pytest.mark.parametrize("platform", ["aarch64", "win_arm64"])
def test_each_torch_package_is_reported_once_per_extra(tmp_path: Path, capsys, platform: str):
    """The base and the extra both carry an edge to the same torch; that is one package, reported once."""
    assert run(tmp_path, make_lock(), platform) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if " from " in line]
    assert lines, "the check must report the torch it found"
    assert len(lines) == len(set(lines)), lines


def test_two_torch_packages_resolving_for_one_environment_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Overlapping markers that resolve two distinct torch packages for one environment are an ambiguous
    fork uv should not emit; fail instead of guessing which one the environment installs."""
    # aarch64's cuda universe: the pinned pair plus a second cu130 edge.
    assert run(tmp_path, make_lock(extra_cuda_torch_edge="2.12.0+cu130"), "aarch64") == 1
    assert "exactly one" in capsys.readouterr().out
    # win_arm64: a second NVIDIA torch with the same registry and wheels -- only the exactly-one rule
    # catches it (the version rule would also fire, but the ambiguity must be reported).
    assert run(tmp_path, make_lock(win_arm_torch_duplicate="2.15.0+cu134"), "win_arm64") == 1
    assert "exactly one" in capsys.readouterr().out


def test_lock_excluding_a_platform_fails(tmp_path: Path):
    text = make_lock().replace(
        "(platform_machine == 'x86_64' or platform_machine == 'aarch64')", "platform_machine == 'x86_64'"
    )
    assert run(tmp_path, text, "aarch64") == 1


def test_x64_guard_reports_the_pinned_pair(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """The guard reads the x64 no-extra/test-only resolutions and reports the pair it vouches for.
    Only win_arm64 is checked: the guard runs whatever --platform asks for."""
    assert run(tmp_path, make_lock(), "win_arm64") == 0
    out = capsys.readouterr().out
    assert f"torch=={X64_TORCH_VERSION} from {PYPI}" in out
    assert f"torchvision=={X64_TORCHVISION_VERSION} from {PYPI}" in out
    assert "[linux/x86_64 | no extra]" in out
    assert "[win32/x64 | test]" in out


def test_x64_cuda_extra_is_guarded(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert run(tmp_path, make_lock(), "win_arm64") == 0
    out = capsys.readouterr().out
    assert f"torch=={TORCH_CUDA_VERSION} from {CU130}" in out
    assert f"torchvision=={TORCHVISION_CUDA_VERSION} from {CU130}" in out
    assert "[linux/x86_64 | cuda]" in out
    assert "[win32/x64 | cuda]" in out


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aarch64_cuda_torch_version": "2.14.0+cu130"},
        {"aarch64_cuda_torchvision_version": "0.29.0+cu130"},
        {"aarch64_cuda_torch_version": "2.14.1+cu128"},
        {"aarch64_cuda_registry": PYPI},
        {"x64_cuda_torch_tag": "cp312-cp312-manylinux_2_28_aarch64"},
        {"x64_cuda_torchvision_tag": "cp312-cp312-manylinux_2_28_aarch64"},
        {"win_x64_cuda_torch_tag": "cp312-cp312-win_arm64"},
        {"win_x64_cuda_torchvision_tag": "cp312-cp312-win_arm64"},
    ],
    ids=[
        "torch-version",
        "torchvision-version",
        "torch-build",
        "registry",
        "linux-torch-wheel",
        "linux-torchvision-wheel",
        "windows-torch-wheel",
        "windows-torchvision-wheel",
    ],
)
def test_x64_cuda_drift_or_missing_wheel_fails(tmp_path: Path, kwargs: dict):
    assert run(tmp_path, make_lock(**kwargs), "win_arm64") == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x64_torch_version": "2.14.1"},
        {"x64_torchvision_version": "0.29.1"},
        {"x64_torch_version": "2.13.0+cu130"},
        {"x64_torch_registry": CU130},
    ],
    ids=["torch-float", "torchvision-float", "torch-local-build", "torch-index"],
)
def test_x64_no_extra_pair_drift_fails(tmp_path: Path, kwargs: dict):
    """The x64 test jobs install the no-extra/test universes and vouch for torch 2.13.0 / torchvision
    0.28.0 from PyPI. The widened constraint range lets a clean solve float the pair anywhere inside
    it -- a local build or another index is drift too -- so the guard must fail. Only win_arm64 is
    checked: the guard runs whatever --platform asks for, and win_arm64 stays well-formed here."""
    assert run(tmp_path, make_lock(**kwargs), "win_arm64") == 1


def test_x64_test_only_universe_is_guarded(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """The x64 lanes install `--extra test`; a torch edge the test extra itself resolves is checked
    too, not just the base's no-extra edges."""
    assert run(tmp_path, make_lock(test_extra_torch_version="2.14.1"), "win_arm64") == 1
    out = capsys.readouterr().out
    # The test universe is the one that broke -- the base's no-extra pair is still well-formed and
    # reported, while the extra's own torch edge makes the test universe resolve a second package.
    assert "[linux/x86_64 | test]" in out
    assert "exactly one" in out
    assert f"torch=={X64_TORCH_VERSION} from {PYPI}" in out


def test_lock_without_a_test_extra_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """The x64 lanes install `--extra test`; a lock whose root has no test extra would drop the
    test-only half of the guard's coverage silently, so the guard must flag it. Only win_arm64 is
    checked: the guard runs whatever --platform asks for, and win_arm64 stays well-formed here."""
    assert run(tmp_path, make_lock(drop_test_extra=True), "win_arm64") == 1
    assert "no `test` extra" in capsys.readouterr().out


@pytest.mark.parametrize("platform", ["aarch64", "win_arm64"])
def test_repo_lockfile_passes(platform: str):
    assert check_platform_locks.main([str(REPO_ROOT / "uv.lock"), "--platform", platform]) == 0
