"""Own background workers and timers; the responder guards callbacks with episode identity."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from .types import Reply

log = logging.getLogger("rl_personas")


class Delivery:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rl_personas")
        self._futures: set[Future[list[Reply]]] = set()
        self._timers: set[threading.Timer] = set()
        self._closed = False

    def submit(self, work: Callable[[], list[Reply]]) -> Future[list[Reply]]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Responder is closed")
            future = self._pool.submit(work)
            self._futures.add(future)
            future.add_done_callback(self._completed)
            return future

    def _completed(self, future: Future[list[Reply]]) -> None:
        with self._lock:
            self._futures.discard(future)

    def schedule(self, delay: float, callback: Callable[[], None]) -> None:
        def run() -> None:
            with self._lock:
                self._timers.discard(timer)
                if self._closed:
                    return
            try:
                callback()
            except Exception:
                log.exception("rl_personas: delivery callback failed")

        with self._lock:
            if self._closed:
                return
            timer = threading.Timer(max(0.0, delay), run)
            timer.daemon = True
            self._timers.add(timer)
            timer.start()

    def cancel_pending(self) -> None:
        with self._lock:
            for timer in self._timers:
                timer.cancel()
            self._timers.clear()
            for future in tuple(self._futures):
                future.cancel()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.cancel_pending()
        self._pool.shutdown(wait=False, cancel_futures=True)
