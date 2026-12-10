"""Bounded asynchronous access to a single model worker."""

import asyncio
import contextvars
import logging
from time import perf_counter

from ..logging_setup import elapsed_ms, event

logger = logging.getLogger(__name__)
from concurrent.futures import ThreadPoolExecutor
from functools import partial


class RAGQueueFull(Exception):
    """The model worker and its waiting slots are occupied."""


class RAGQueue:
    def __init__(self, *, max_waiting=2, timeout=30.0):
        if max_waiting < 0 or timeout <= 0:
            raise ValueError('Queue limit must be non-negative and timeout positive')
        self.max_waiting = max_waiting
        self.timeout = timeout
        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rag')
        self._tasks = set()
        self._running = set()
        self._closed = False

    async def run(self, function, *args):
        if self._closed or len(self._tasks) >= self.max_waiting + 1:
            event(logger, 'queue_full', 'fallback')
            raise RAGQueueFull()
        start = perf_counter()
        state = {'running': False}
        context = contextvars.copy_context()

        async def execute():
            async with self._lock:
                state['running'] = True
                current = asyncio.current_task()
                self._running.add(current)
                try:
                    loop = asyncio.get_running_loop()
                    return await loop.run_in_executor(self._executor, context.run, partial(function, *args))
                finally:
                    self._running.discard(current)

        task = asyncio.create_task(execute())
        self._tasks.add(task)

        def finished(done):
            self._tasks.discard(done)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finished)
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=self.timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.TimeoutError):
                event(logger, 'timeout', 'fallback', elapsed_ms(start))
            if not state['running']:
                task.cancel()
            raise

    async def close(self):
        self._closed = True
        for task in tuple(self._tasks - self._running):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
        self._executor.shutdown(wait=True)
