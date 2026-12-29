"""Run coroutines from synchronous code.

One background loop is shared by the whole process. Async HTTP clients tie their
connections to the loop they first ran on, so calling ``asyncio.run`` once per case
breaks them on the second call.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_thread: threading.Thread | None = None


def _get_loop() -> asyncio.AbstractEventLoop:
    global _loop, _thread
    with _lock:
        if _loop is None or _thread is None or not _thread.is_alive():
            _loop = asyncio.new_event_loop()
            _thread = threading.Thread(target=_loop.run_forever, name="plumbeval-loop", daemon=True)
            _thread.start()
        return _loop


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` on the shared loop and block until it finishes."""
    loop = _get_loop()
    if threading.current_thread() is _thread:
        coro.close()
        raise RuntimeError(
            "an async evaluator or target called a blocking plumbeval function; "
            "use the async version (for example aevaluate) there"
        )
    return asyncio.run_coroutine_threadsafe(coro, loop).result()
