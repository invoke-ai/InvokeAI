"""The canonical timestamp text."""

from datetime import datetime

from invokeai.app.services.shared.database.types import timestamp_text


def test_timestamp_text_pads_every_field_whatever_the_platform() -> None:
    # strftime leaves a year below 1000 unpadded on glibc, which sorts above every real timestamp as text.
    assert timestamp_text(datetime(99, 1, 2, 3, 4, 5, 6000)) == "0099-01-02 03:04:05.006"
    assert timestamp_text(datetime(2026, 12, 31, 23, 59, 59, 123999)) == "2026-12-31 23:59:59.123"
