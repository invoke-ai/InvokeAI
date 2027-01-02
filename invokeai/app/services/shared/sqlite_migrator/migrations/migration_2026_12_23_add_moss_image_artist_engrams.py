"""Record which MOSS-Image checkpoints carry a MOSS-TARD artist engram table.

`Main_Checkpoint_MossImage_Config.has_artist_engrams` defaults to False and is set when a file is identified. A
MOSS-TARD checkpoint installed before the field existed identified as a plain MOSS-Image checkpoint (it only failed to
load), so its record says False and its table would never be offered. The checkpoint's header is read where the file is
still there; a record whose file cannot be read stays False, which is what it was being treated as.

Mirrors `2026_10_01_add_anima_variant`, as a portable migration, which every migration after the cutover is.
"""

import json
from logging import Logger
from pathlib import Path
from typing import Any

from safetensors import safe_open
from sqlalchemy import column, select, table, update

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_common import (
    PortableMigration,
    PortableMigrationContext,
)

# Kept literal rather than imported from the engrams module: a migration must keep meaning what it meant when it was
# written, whatever that module later renames.
_VOCAB_METADATA = "vocab_json"
_TENSOR_KEY_METADATA = "engram.tensor_key"
_TABLE_KEYS = ("moss_engrams.weight", "weight")
_TABLE_WIDTH = 4096
_FLOAT_DTYPES = frozenset({"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"})

_MODELS = table("models", column("id"), column("config"))


def _carries_engram_table(path: Path) -> bool:
    """Whether the header holds a float table `[len(artists), K > 0, 4096]` and a `vocab_json` naming its artists."""
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        keys = set(checkpoint.keys())
        named = metadata.get(_TENSOR_KEY_METADATA)
        key = next((candidate for candidate in (named, *_TABLE_KEYS) if candidate and candidate in keys), None)
        if key is None or not metadata.get(_VOCAB_METADATA):
            return False
        tensor = checkpoint.get_slice(key)
        shape = tensor.get_shape()
        dtype = tensor.get_dtype()
    try:
        artists = json.loads(metadata[_VOCAB_METADATA]).get("artists")
    except (ValueError, AttributeError):
        return False
    return (
        isinstance(artists, list)
        and len(artists) > 0
        and dtype in _FLOAT_DTYPES
        and len(shape) == 3
        and shape[0] == len(artists)
        and shape[1] > 0
        and shape[2] == _TABLE_WIDTH
    )


def _add_artist_engram_flags(app_config: InvokeAIAppConfig, context: PortableMigrationContext) -> None:
    rows = context.conn.execute(select(_MODELS.c.id, _MODELS.c.config)).all()
    migrated = 0
    for model_id, config_json in rows:
        config: dict[str, Any] = json.loads(config_json)
        if (
            config.get("type") != "main"
            or config.get("base") != "moss-image"
            or config.get("format") != "checkpoint"
            or "has_artist_engrams" in config
        ):
            continue
        config["has_artist_engrams"] = _file_has_engram_table(app_config.models_path, config, context.logger)
        context.conn.execute(update(_MODELS).where(_MODELS.c.id == model_id).values(config=json.dumps(config)))
        migrated += config["has_artist_engrams"]
    if migrated:
        context.logger.info(f"Found a MOSS-TARD engram table in {migrated} MOSS-Image checkpoint(s)")


def _file_has_engram_table(models_path: Path, config: dict[str, Any], logger: Logger) -> bool:
    raw_path = config.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return False
    path = Path(raw_path)
    if not path.is_absolute():
        path = models_path / path
    try:
        return _carries_engram_table(path)
    except Exception as e:
        logger.warning("Could not read the header of MOSS-Image model %s (%s); it has no engram table.", raw_path, e)
        return False


def build_migration(app_config: InvokeAIAppConfig) -> PortableMigration:
    return PortableMigration(
        id="2026_12_23_add_moss_image_artist_engrams",
        depends_on="2026_12_14_add_usernames",
        callback=lambda context: _add_artist_engram_flags(app_config, context),
    )
