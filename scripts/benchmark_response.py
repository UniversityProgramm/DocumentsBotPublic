"""Measure response latency using the real handler and a temporary SQLite index."""

import argparse
import asyncio
import contextvars
import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from aiogram import Bot
from aiogram.methods import DeleteMessage
from aiogram.types import Message, Update

from documents_bot.ai import rag
from documents_bot.ai.entities import GLiNEREntityExtractor
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore
from documents_bot.telegram.handlers import WAITING_MESSAGE, create_dispatcher
from scripts.evaluate_rag import questions, synthetic_word

row_context = contextvars.ContextVar('benchmark_row')


def timed_function(function, field):
    """Record each call against its request, even when requests share a worker pool."""
    def wrapper(*args, **kwargs):
        started = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            row = row_context.get()
            row[field] = row.get(field, 0) + perf_counter() - started
    return wrapper


class TimedLock:
    def __init__(self, lock):
        self.lock = lock

    def __enter__(self):
        started = perf_counter()
        self.lock.acquire()
        row = row_context.get()
        row['model_lock_seconds'] = perf_counter() - started
        row['_lock_started'] = perf_counter()

    def __exit__(self, *args):
        row = row_context.get()
        row['locked_seconds'] = perf_counter() - row.pop('_lock_started')
        self.lock.release()


class TimedModel:
    def __init__(self, **kwargs):
        self.model = rag._load_llama(seed=42, **kwargs)

    def tokenize(self, *args, **kwargs):
        start = perf_counter()
        result = self.model.tokenize(*args, **kwargs)
        row = row_context.get()
        row['tokenize_seconds'] = row.get('tokenize_seconds', 0) + perf_counter() - start
        return result

    def create_chat_completion(self, **kwargs):
        start = perf_counter()
        response = self.model.create_chat_completion(**kwargs)
        row = row_context.get()
        row['model_seconds'] = perf_counter() - start
        row['usage'] = response.get('usage', {})
        return response


class TimedService:
    def __init__(self, service):
        self.service = service

    def search(self, query):
        return self._run(self.service.search, query)

    def retrieve(self, query):
        return self._run(self.service.retrieve, query)

    def _run(self, method, query):
        started = perf_counter()
        result = method(query)
        row_context.get().update(search_seconds=perf_counter() - started, source_count=len(result))
        return result


class TimedAnswerer:
    def __init__(self, model, gpu_layers):
        self.answerer = rag.RAGAnswerer(model, model_factory=TimedModel, gpu_layers=gpu_layers)
        self.answerer._lock = TimedLock(self.answerer._lock)

    def prepare_answer(self, query, sources):
        row = row_context.get()
        started = perf_counter()
        prepared = self.answerer.prepare_answer(query, sources)
        row['preparation_seconds'] = perf_counter() - started
        row['_prepared_finished'] = perf_counter()
        if isinstance(prepared, rag.GroundedAnswer):
            self._record_answer(prepared)
        return prepared

    def answer_prepared(self, query, sources, prepared):
        row = row_context.get()
        started = perf_counter()
        row['queue_seconds'] = started - row['_prepared_finished']
        answer = self.answerer.answer_prepared(query, sources, prepared)
        row['answer_seconds'] = perf_counter() - started
        self._record_answer(answer)
        return answer

    @staticmethod
    def _record_answer(answer):
        row = row_context.get()
        row['outcome'] = ('failure' if answer is None or answer.failed else
                          'insufficient' if answer.insufficient else 'answer')
        if answer:
            row['answer'] = answer.text
            row['citations'] = [{'id': item.id, 'page': item.page} for item in answer.sources]
        return answer


async def run(service, answerer, selected, gpu_layers, startup_warmup=False):
    bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
    rag_dispatcher = create_dispatcher(service, answerer=answerer, default_mode='rag')
    source_dispatcher = create_dispatcher(service, default_mode='sources')
    rows = []

    async def record_message(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            return True
        row = row_context.get()
        now = perf_counter() - row['_started']
        if method.text == WAITING_MESSAGE:
            row['status_seconds'] = now
            return Message.model_validate({'message_id': 1, 'date': 1700000000,
                'chat': {'id': method.chat_id, 'type': 'private'}, 'text': method.text}, context={'bot': bot})
        row.setdefault('first_answer_seconds', now)
        row['last_answer_seconds'] = now
        row['messages'] = row.get('messages', 0) + 1
        if 'Модель занята. Показаны результаты поиска.' in method.text:
            row['outcome'] = 'queue_fallback'
        return True

    bot.session.make_request = record_message

    async def dispatch(item, phase, sequence, sources=False, concurrency=1):
        row = {'question_id': item['number'], 'phase': phase, 'sequence': sequence,
               'mode': 'sources' if sources else 'rag', 'concurrency': concurrency,
               'gpu_layers': gpu_layers, '_started': perf_counter()}
        token = row_context.set(row)
        try:
            update = Update.model_validate({'update_id': sequence, 'message': {
                'message_id': sequence, 'date': 1700000000,
                'chat': {'id': sequence, 'type': 'private'},
                'from': {'id': sequence, 'is_bot': False, 'first_name': 'Test'},
                'text': item['question']}})
            await (source_dispatcher if sources else rag_dispatcher).feed_update(bot, update)
            row['total_seconds'] = perf_counter() - row['_started']
            if sources:
                row['outcome'] = 'sources'
            rows.append(row)
        finally:
            row.pop('_started', None)
            row.pop('_prepared_finished', None)
            row_context.reset(token)

    try:
        # Install once for the whole run. The ContextVar tracks each request
        # across asyncio.to_thread, unlike a shared mutable recorder.
        with ExitStack() as stack:
            for name, field in (('_candidate_passages', 'candidates_seconds'),
                                ('_verified_answer', 'verification_seconds'),
                                ('_complete_facts', 'fact_completion_seconds')):
                original = getattr(rag, name)
                stack.enter_context(patch.object(rag, name, timed_function(original, field)))
            if startup_warmup:
                warmup_row = {'phase': 'startup_warmup', 'gpu_layers': gpu_layers}
                token = row_context.set(warmup_row)
                try:
                    started = perf_counter()
                    warmup_row['succeeded'] = await asyncio.to_thread(answerer.answerer.warmup)
                    warmup_row['total_seconds'] = perf_counter() - started
                    rows.append(warmup_row)
                finally:
                    row_context.reset(token)
                await dispatch(selected[0], 'first_after_warmup', 1)
            else:
                await dispatch(selected[0], 'cold', 1)
            for i, item in enumerate(selected, 2):
                await dispatch(item, 'warm', i)
            await dispatch(selected[0], 'isolated', 19, sources=True)
            await asyncio.gather(*(dispatch(selected[i], 'concurrent', 20 + i, concurrency=4)
                                   for i in range(3)),
                                 dispatch(selected[0], 'concurrent', 23, sources=True, concurrency=4))
    finally:
        await rag_dispatcher.emit_shutdown()
        await bot.session.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=Path('.models/Qwen3.5-9B-Q8_0.gguf'))
    parser.add_argument('--gpu-layers', type=int, default=-1)
    parser.add_argument('--startup-warmup', action='store_true')
    args = parser.parse_args()
    primary = {item['number']: item for item in questions('primary')}
    transfer = {item['number']: item for item in questions('transfer')}
    selected = [primary[2], primary[43], transfer[208], transfer[210], primary[12], primary[42]]
    extractor = GLiNEREntityExtractor.from_pretrained('.models/gliner-multi-v2.1')
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        directory = root / 'documents'
        shutil.copytree('documents', directory)
        synthetic_word(directory)
        store = PersistentStore(root / 'index.sqlite3', directory)
        try:
            report = store.sync()
            if report.failed:
                raise RuntimeError(f'Indexing failed for {len(report.failed)} documents')
            service = TimedService(SearchService(connection=store.connection, documents_provider=store.documents,
                                                 entity_extractor=extractor))
            rows = asyncio.run(run(service, TimedAnswerer(args.model, args.gpu_layers), selected,
                                   args.gpu_layers, startup_warmup=args.startup_warmup))
        finally:
            store.close()
    with args.output.open('x', encoding='utf-8') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(row['phase'], row.get('question_id'), row.get('mode'),
                  round(row['total_seconds'], 3), row.get('outcome', row.get('succeeded')))


if __name__ == '__main__':
    main()
