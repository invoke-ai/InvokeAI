"""The external models an admin deleted on purpose.

Auto-install queues every catalog model of a configured provider, so a deleted model would come back at the next
start. The sources (`external://<provider>/<model>`) of deleted models are kept in the app settings; auto-install skips
them, and installing the model again takes it off the list.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from threading import Lock
from typing import Protocol

DISMISSED_SETTING = "external_models.dismissed"

_logger = logging.getLogger(__name__)


class SettingsStore(Protocol):
    """A key-value store of strings: the app settings service."""

    def get(self, key: str) -> str | None: ...

    def set(self, key: str, value: str) -> None: ...


class _MemoryStore:
    def __init__(self) -> None:
        self._values: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self._values.get(key)

    def set(self, key: str, value: str) -> None:
        self._values[key] = value


class ExternalModelDismissals:
    """`store` is the app settings service; without one, the list lasts only as long as the process."""

    def __init__(self, store: SettingsStore | None = None) -> None:
        self._store: SettingsStore = store if store is not None else _MemoryStore()
        self._lock = Lock()

    def sources(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._read())

    def add(self, sources: Iterable[str]) -> None:
        with self._lock:
            self._write(self._read() | set(sources))

    def remove(self, sources: Iterable[str]) -> None:
        with self._lock:
            current = self._read()
            remaining = current - set(sources)
            if remaining != current:
                self._write(remaining)

    def _read(self) -> set[str]:
        raw = self._store.get(DISMISSED_SETTING)
        if raw is None:
            return set()
        try:
            loaded = json.loads(raw)
        except ValueError:
            loaded = None
        if not isinstance(loaded, list):
            _logger.warning(
                "The list of deleted external models (%s) is not valid; treating it as empty", DISMISSED_SETTING
            )
            return set()
        return {item for item in loaded if isinstance(item, str)}

    def _write(self, sources: set[str]) -> None:
        self._store.set(DISMISSED_SETTING, json.dumps(sorted(sources)))
