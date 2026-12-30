"""Read and validate shard indexes using only the standard library."""

from collections.abc import Callable
from pathlib import Path, PureWindowsPath


def validate_shard_index_weight_map(
    index_path: Path, index: object, is_component_safe: Callable[[str], bool]
) -> dict[str, str]:
    """Return a decoded shard index's non-empty tensor-to-shard mapping after textual path checks.

    `is_component_safe` applies the caller's platform-specific or portable rule to each Windows-parsed component.
    """
    shard_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(shard_map, dict) or not shard_map:
        raise ValueError(f"{index_path} has no weight_map.")
    for key, name in shard_map.items():
        path = PureWindowsPath(name) if isinstance(name, str) else None
        if (
            path is None
            or path.drive
            or path.root
            or not path.parts
            or not all(is_component_safe(part) for part in path.parts)
        ):
            raise ValueError(
                f"{index_path} maps {key!r} to {name!r}, which is not a relative path inside the model folder."
            )
    return shard_map
