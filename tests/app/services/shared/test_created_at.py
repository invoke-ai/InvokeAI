"""The rules a stated creation time must meet, which the media services own."""

from datetime import datetime, timedelta, timezone

import pytest

from invokeai.app.services.shared.created_at import InvalidCreatedAtError, resolve_created_at, source_created_at


def test_no_stated_time_means_created_now() -> None:
    assert resolve_created_at(None, False) is None
    assert resolve_created_at(None, True) is None


def test_a_stated_time_is_converted_to_utc_and_a_naive_one_is_read_as_utc() -> None:
    assert resolve_created_at(datetime.fromisoformat("2020-05-06T10:00:00+02:00"), False) == datetime(
        2020, 5, 6, 8, tzinfo=timezone.utc
    )
    assert resolve_created_at(datetime(2020, 5, 6, 10), False) == datetime(2020, 5, 6, 10, tzinfo=timezone.utc)


def test_a_time_in_the_future_is_clamped_to_now() -> None:
    clamped = resolve_created_at(datetime.now(timezone.utc) + timedelta(days=30), False)

    assert clamped is not None
    assert datetime.now(timezone.utc) - timedelta(seconds=5) < clamped <= datetime.now(timezone.utc)


@pytest.mark.parametrize("moment", ["1969-12-31T23:59:59+00:00", "0099-01-01T00:00:00", "0001-01-01T00:00:00+01:00"])
def test_a_time_before_1970_or_out_of_range_is_refused(moment: str) -> None:
    with pytest.raises(InvalidCreatedAtError):
        resolve_created_at(datetime.fromisoformat(moment), False)


def test_a_time_on_an_intermediate_is_refused() -> None:
    with pytest.raises(InvalidCreatedAtError):
        resolve_created_at(datetime(2020, 5, 6, tzinfo=timezone.utc), True)


def test_a_copy_takes_the_source_time_and_falls_back_to_now_when_the_rules_refuse_it() -> None:
    assert source_created_at("2020-05-06 08:00:00.123") == datetime(2020, 5, 6, 8, 0, 0, 123000, tzinfo=timezone.utc)
    assert source_created_at("1969-01-01 00:00:00.000") is None
