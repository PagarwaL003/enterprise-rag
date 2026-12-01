"""Per-user rate limiting (fixed one-minute windows).

Each question costs seconds of GPU time on a single local GPU, so one user (or a script with a
leaked token) could starve everyone else. Fixed windows are coarse but cheap: one INCR per
request. With Redis the count is shared across API replicas; without it, it is per process.
"""

import threading
import time


class RateLimiter:
    def __init__(self, limit: int, window_s: int = 60, redis=None, clock=time.time):
        self.limit, self.window_s, self.redis, self.clock = limit, window_s, redis, clock
        self._counts: dict[tuple[str, int], int] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> tuple[bool, int]:
        """Count one request. Returns (allowed, seconds until the window resets)."""
        if self.limit <= 0:
            return True, 0
        now = self.clock()
        window = int(now // self.window_s)
        retry_after = max(1, int((window + 1) * self.window_s - now))
        if self.redis is not None:
            rkey = f"rl:{key}:{window}"
            pipe = self.redis.pipeline()
            pipe.incr(rkey)
            pipe.expire(rkey, self.window_s + 5)
            count = pipe.execute()[0]
        else:
            with self._lock:
                self._counts = {k: v for k, v in self._counts.items() if k[1] >= window}   # drop old windows
                count = self._counts[(key, window)] = self._counts.get((key, window), 0) + 1
        return count <= self.limit, retry_after
