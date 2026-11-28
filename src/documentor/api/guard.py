"""Limits that keep the public demo inside Groq's free tier.

The free plan allows about 200K tokens a day for the answer model, and one question uses about 2,100,
so the whole site gets a daily budget of model calls. Cache hits cost no tokens and don't count.
Per-visitor limits stop one person from using up the day's budget.
"""
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

MESSAGES = {
    "daily": "The demo has used today's free model budget. It resets at 00:00 UTC (05:30 IST); please try again then.",
    "ip_minute": "That's a lot of questions in a minute. Please wait a moment and try again.",
    "ip_day": "You've reached today's question limit for this demo. Thanks for trying it!",
}


class Guard:
    def __init__(self, daily_limit: int = 80, per_ip_per_minute: int = 5, per_ip_per_day: int = 30,
                 clock=time.time):
        self.daily_limit = daily_limit
        self.per_ip_per_minute = per_ip_per_minute
        self.per_ip_per_day = per_ip_per_day
        self.clock = clock
        self.lock = threading.Lock()
        self.day = None
        self.calls_today = 0
        self.ip_day: dict[str, int] = defaultdict(int)
        self.ip_recent: dict[str, deque] = defaultdict(deque)

    @classmethod
    def from_env(cls) -> "Guard":
        env = lambda name, default: int(os.environ.get(name, default))
        return cls(env("DOCUMENTOR_DAILY_LIMIT", 80), env("DOCUMENTOR_IP_PER_MINUTE", 5),
                   env("DOCUMENTOR_IP_PER_DAY", 30))

    def _roll(self, now: float) -> None:
        day = datetime.fromtimestamp(now, timezone.utc).date()
        if day != self.day:
            self.day, self.calls_today = day, 0
            self.ip_day.clear()
            self.ip_recent.clear()

    def check(self, ip: str) -> str | None:
        """The reason a question is refused, or None. An accepted question counts against the visitor."""
        with self.lock:
            now = self.clock()
            self._roll(now)
            if self.calls_today >= self.daily_limit:
                return "daily"
            recent = self.ip_recent[ip]
            while recent and recent[0] <= now - 60:
                recent.popleft()
            if len(recent) >= self.per_ip_per_minute:
                return "ip_minute"
            if self.ip_day[ip] >= self.per_ip_per_day:
                return "ip_day"
            recent.append(now)
            self.ip_day[ip] += 1
            return None

    def record_model_call(self) -> None:
        with self.lock:
            self._roll(self.clock())
            self.calls_today += 1

    def remaining(self) -> int:
        with self.lock:
            self._roll(self.clock())
            return max(0, self.daily_limit - self.calls_today)
