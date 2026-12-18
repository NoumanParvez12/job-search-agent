
import threading
from datetime import datetime, timedelta, timezone
 
 
class DailyQuota:
    """A global counter of live agent searches that resets at 00:00 UTC.
 
    It lives in memory, so it resets when the server restarts and is not shared between workers.
    """
 
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._day: str | None = None
        self._used = 0
 
    @staticmethod
    def _now(now: datetime | None) -> datetime:
        return now or datetime.now(timezone.utc)
 
    def _roll(self, now: datetime) -> None:
        today = now.strftime("%Y-%m-%d")
        if today != self._day:
            self._day = today
            self._used = 0
 
    def take(self, limit: int, now: datetime | None = None) -> bool:
        """Use one slot. Returns False, and uses nothing, when the day's limit is reached."""
        now = self._now(now)
        with self._lock:
            self._roll(now)
            if self._used >= limit:
                return False
            self._used += 1
            return True
 
    def refund(self) -> None:
        """Give back one slot, for a request that failed before it could spend any LLM tokens."""
        with self._lock:
            if self._used > 0:
                self._used -= 1
 
    def status(self, limit: int, now: datetime | None = None) -> dict:
        now = self._now(now)
        with self._lock:
            self._roll(now)
            used = self._used
        midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return {
            "limit": limit,
            "used": used,
            "remaining": max(limit - used, 0),
            "resets_in_s": int((midnight - now).total_seconds()),
        }
 
    def reset(self) -> None:
        with self._lock:
            self._day = None
            self._used = 0