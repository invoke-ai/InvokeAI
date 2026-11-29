"""The canonical timestamp text, and the moments a record may say it was created at."""

from datetime import datetime, timedelta, timezone

import pytest

from invokeai.app.services.shared.database.types import backdated_moment, backdated_timestamp_text, timestamp_text


def test_timestamp_text_pads_every_field_whatever_the_platform() -> None:
    # strftime leaves a year below 1000 unpadded on glibc, which sorts above every real timestamp as text.
    assert timestamp_text(datetime(99, 1, 2, 3, 4, 5, 6000)) == "0099-01-02 03:04:05.006"
    assert timestamp_text(datetime(2026, 12, 31, 23, 59, 59, 123999)) == "2026-12-31 23:59:59.123"


def test_backdated_moment_converts_to_utc_and_reads_a_naive_time_as_utc() -> None:
    assert backdated_timestamp_text(datetime.fromisoformat("2020-05-06T10:00:00+02:00")) == "2020-05-06 08:00:00.000"
    assert backdated_timestamp_text(datetime(2020, 5, 6, 10, 0, 0)) == "2020-05-06 10:00:00.000"


def test_backdated_moment_clamps_the_future_to_now() -> None:
    clamped = backdated_moment(datetime.now(timezone.utc) + timedelta(days=30))

    assert clamped <= datetime.now(timezone.utc)
    assert clamped > datetime.now(timezone.utc) - timedelta(seconds=5)


@pytest.mark.parametrize("moment", ["1969-12-31T23:59:59+00:00", "0001-01-01T00:00:00+01:00", "0099-01-01T00:00:00"])
def test_backdated_moment_refuses_a_time_before_1970_or_out_of_range(moment: str) -> None:
    with pytest.raises(ValueError):
        backdated_moment(datetime.fromisoformat(moment))
