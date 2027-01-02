"""Equivalent worker URLs share transfer coordination, not credentials."""

import pytest

from invokeai.app.invocations.remote_worker import model_transfer_state as state


@pytest.mark.parametrize(
    ("first_url", "second_url", "shared"),
    [
        ("http://Worker:80/Invoke/", "http://worker/Invoke", True),
        ("https://Worker:443", "https://worker", True),
        ("https://worker/Invoke", "https://worker/invoke", False),
        ("https://worker", "https://worker:9443", False),
        ("http://worker", "https://worker", False),
    ],
)
def test_transfer_identity(first_url, second_url, shared):
    first_id, first = state.register_model_transfer(first_url, "model-hash")
    try:
        second_id, second = state.register_model_transfer(second_url, "model-hash")
        try:
            assert (first.shared_lock is second.shared_lock) is shared
            assert state.another_generation_needs_model(first) is shared
            second.cancel_requested.set()
            assert not state.another_generation_needs_model(first)
        finally:
            state.unregister_model_transfer(second_id)
    finally:
        state.unregister_model_transfer(first_id)
