import asyncio
import threading

import pytest

from documents_bot.ai.queue import RAGQueue, RAGQueueFull
from documents_bot.ai.rag import RAGAnswerer
from documents_bot.ai import rag
from documents_bot.core.models import SearchResult


def test_queue_bounds_waiting_and_keeps_worker_busy_after_timeout():
    async def exercise():
        started = threading.Event()
        release = threading.Event()
        calls = []

        def generate(value):
            calls.append(value)
            if value == 1:
                started.set()
                release.wait(5)
            return value

        queue = RAGQueue(max_waiting=1, timeout=0.1)
        try:
            first = asyncio.create_task(queue.run(generate, 1))
            assert await asyncio.to_thread(started.wait, 2)
            second = asyncio.create_task(queue.run(generate, 2))
            await asyncio.sleep(0)
            with pytest.raises(RAGQueueFull):
                await queue.run(generate, 3)
            with pytest.raises(asyncio.TimeoutError):
                await first
            with pytest.raises(asyncio.TimeoutError):
                await second
            assert calls == [1]
            release.set()
            await queue.close()
            assert calls == [1]
        finally:
            release.set()
            await queue.close()

    asyncio.run(exercise())


def test_warmup_loads_and_reuses_model():
    calls = []

    class Model:
        def create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}

    model = Model()
    loaded = []
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: loaded.append(1) or model)
    assert answerer.warmup()
    assert loaded == [1]
    assert len(calls) == 1


def test_prepared_answer_reuses_candidates(monkeypatch):
    calls = []
    original = rag._candidate_passages

    def candidates(*args):
        calls.append(1)
        return original(*args)

    class Model:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}

    monkeypatch.setattr(rag, '_candidate_passages', candidates)
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model())
    sources = [SearchResult('a.pdf', 'A', 'Записи делаются ежедневно.', 2, None)]
    prepared = answerer.prepare_answer('Что записывать?', sources)
    result = answerer.answer_prepared('Что записывать?', sources, prepared)
    assert result.sources == tuple(sources)
    assert len(calls) == 1
