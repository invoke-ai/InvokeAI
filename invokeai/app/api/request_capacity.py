"""Nonblocking request admission shared by HTTP ingress and upload workers."""

from threading import Lock
from typing import Literal


class RequestCapacity:
    def __init__(self, maximum: int, per_user: int | None = None) -> None:
        self._maximum = maximum
        self._per_user = per_user
        self._lock = Lock()
        self._active = 0
        self._active_by_user: dict[str, int] = {}

    def claim(self, user_id: str | None) -> Literal["global", "user"] | None:
        """Return the exhausted limit, or None when this request claimed a slot."""
        with self._lock:
            if self._active >= self._maximum:
                return "global"
            if user_id is not None:
                count = self._active_by_user.get(user_id, 0)
                if self._per_user is not None and count >= self._per_user:
                    return "user"
                self._active_by_user[user_id] = count + 1
            self._active += 1
            return None

    def release(self, user_id: str | None) -> None:
        with self._lock:
            self._active -= 1
            if user_id is not None:
                self._active_by_user[user_id] -= 1
                if self._active_by_user[user_id] == 0:
                    del self._active_by_user[user_id]
