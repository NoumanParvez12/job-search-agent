from datetime import datetime, timezone

from src.api.quota import DailyQuota


def at(day: int, hour: int = 12) -> datetime:
    return datetime(2026, 12, day, hour, 0, tzinfo=timezone.utc)


def test_stops_at_the_limit():
    q = DailyQuota()
    assert [q.take(2, at(18)) for _ in range(3)] == [True, True, False]
    assert q.status(2, at(18))["remaining"] == 0


def test_resets_on_a_new_utc_day():
    q = DailyQuota()
    assert q.take(1, at(18, 23)) is True
    assert q.take(1, at(18, 23)) is False
    assert q.take(1, at(19, 0)) is True


def test_refund_gives_back_a_slot_and_never_goes_negative():
    q = DailyQuota()
    q.refund()
    assert q.status(3, at(18))["used"] == 0
    q.take(3, at(18))
    q.refund()
    assert q.status(3, at(18))["used"] == 0


def test_zero_limit_allows_nothing():
    assert DailyQuota().take(0, at(18)) is False


def test_status_counts_down_to_midnight():
    q = DailyQuota()
    assert q.status(5, at(18, 23))["resets_in_s"] == 3600