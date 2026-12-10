"""Run RAG diagnostics through the Telegram handler without sending messages."""

import argparse
import asyncio
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from aiogram import Bot
from aiogram.methods import DeleteMessage, SendMessage
from aiogram.types import Message, Update
from docx import Document as Word

from documents_bot.ai import rag
from documents_bot.__main__ import _load_extractor
from documents_bot.config import load_settings
from documents_bot.core.storage import PersistentStore
from documents_bot.core.importer import load_document, load_documents
from documents_bot.core.search import SearchService
from documents_bot.telegram.handlers import WAITING_MESSAGE, create_dispatcher

REPORT = Path('scripts/data/primary.json')
TRANSFER = Path('scripts/data/rag-transfer-questions.json')
HOLDOUT = Path('scripts/data/rag-holdout-questions.json')
SELECTION = Path('scripts/data/rag-selection-2026-12-04-holdout.json')
PARAPHRASES = [
    (101, 'СТО 014: в какой последовательности складывать анкету, дневник и задание?'),
    (102, 'Чьи подписи нужны на первой странице отчёта колледжа по практике в организации?'),
    (103, 'СТО 006 разрешает печатать работу на двух сторонах бумаги?'),
    (104, 'Где оставлять примечание в виде сноски к ячейке таблицы по СТО 006?'),
    (105, 'В курсовой по СТО 006 много программного кода: куда его поместить?'),
    (106, 'Чем надо пояснять расчёты и представление единиц величин по СТО 006?'),
    (143, 'Как заранее записаться на пайку в мастерскую и за сколько дней?'),
    (148, 'Берут ли депозит за коврик для пайки и сколько он составляет?'),
]


def synthetic_word(root, filename='учебный-центр.docx'):
    path = root / filename
    document = Word()
    document.add_heading('Регламент учебного центра', 0)
    document.add_paragraph('Термоковрик после пайки возвращают дежурному лаборанту.')
    document.add_paragraph('Защитные очки выдают на пять рабочих дней. Продление оформляет заведующий мастерской.')
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = 'Бронирование учебной мастерской для пайки'
    table.cell(0, 1).text = ('Заявку подают не позднее чем за три рабочих дня через журнал заявок '
                             'учебного центра. Подтверждение получает автор заявки.')
    document.save(path)
    return load_document(path, root, {})


class Recorder:
    def __init__(self, model_path, gpu_layers, replay, *, context_size=rag.DEFAULT_CONTEXT_SIZE, max_tokens=rag.DEFAULT_MAX_TOKENS, summary=False):
        self.model = None
        self.answerer = rag.RAGAnswerer(model_path, gpu_layers=gpu_layers, model_factory=self.load, context_size=context_size, max_tokens=max_tokens, include_summary=summary)
        self.summary_enabled = self.answerer.summary_enabled
        self.replay = replay
        self.row = {}
        self.service = None
        self.replay_error = None
        self.token_index = 0
        self.call_index = 0

    def load(self, **kwargs):
        if self.replay is None:
            self.model = rag._load_llama(seed=42, **kwargs)
        return self

    def tokenize(self, *args, **kwargs):
        fingerprint = {'sha256': hashlib.sha256(args[0]).hexdigest(),
                       'args': list(args[1:]), 'kwargs': kwargs}
        if self.replay is not None:
            recording = self.replay[self.row['number']]
            calls = recording.get('tokenization')
            if calls is None:
                return []  # Legacy recordings are accepted only if the final model input matches.
            if self.token_index >= len(calls) or any(calls[self.token_index].get(k) != v for k, v in fingerprint.items()):
                self._replay_fail('Токенизация отличается')
            length = calls[self.token_index].get('length')
            if type(length) is not int or length < 0:
                self._replay_fail('Отсутствует длина токенизации')
            self.token_index += 1
            self.row.setdefault('tokenization', []).append(dict(fingerprint, length=length))
            return [0] * length
        tokens = self.model.tokenize(*args, **kwargs)
        self.row.setdefault('tokenization', []).append(dict(fingerprint, length=len(tokens)))
        return tokens

    def _replay_fail(self, message):
        self.replay_error = ValueError(f'{message}, вопрос {self.row["number"]}')
        raise self.replay_error

    def create_chat_completion(self, **kwargs):
        self.row['model_input'] = kwargs
        start = perf_counter()
        if self.replay is not None:
            recording = self.replay[self.row['number']]
            calls = recording.get('model_calls')
            if calls is None:
                calls = [{'input': recording['model_input'], 'response': recording['model_response'],
                          'token_end': len(recording.get('tokenization', []))}]
            if self.call_index >= len(calls):
                self._replay_fail('Лишний вызов модели')
            call = calls[self.call_index]
            if (self.row['question'] != recording['question'] or kwargs != call['input']
                    or ('tokenization' in recording and self.token_index != call['token_end'])):
                self._replay_fail('Вход модели изменился')
            response = call['response']
        else:
            response = self.model.create_chat_completion(**kwargs)
        duration = perf_counter() - start
        self.row['model_response'] = response
        self.row['model_seconds'] = (self.row.get('model_seconds') or 0) + duration
        self.row.setdefault('model_calls', []).append({
            'input': kwargs, 'response': response,
            'token_end': self.token_index if self.replay is not None else len(self.row.get('tokenization', [])),
            'seconds': duration,
        })
        self.call_index += 1
        return response

    def retrieve(self, query):
        start = perf_counter()
        sources = self.service.retrieve(query)
        self.row['search_seconds'] = perf_counter() - start
        self.row['context'] = [asdict(source) for source in sources]
        return sources

    def answer_with_sources(self, query, sources):
        def record_candidates(*args, **kwargs):
            passages = candidates(*args, **kwargs)
            self.row['candidates'] = [asdict(item) for item in passages]
            return passages

        def record_verification(*args, **kwargs):
            answer = verify(*args, **kwargs)
            self.row['verified_ids'] = ([
                i for i, item in enumerate(args[1], 1) if item in answer.sources
            ] if answer is not None else [])
            return answer

        candidates = rag._candidate_passages
        verify = rag._verified_answer
        start = perf_counter()
        with patch.object(rag, '_candidate_passages', record_candidates), patch.object(
            rag, '_verified_answer', record_verification
        ):
            answer = self.answerer.answer_with_sources(query, sources)
        self.row['answer_seconds'] = perf_counter() - start
        self.row['summary'] = answer.summary if answer else None
        self.row['summary_candidates'] = len(rag._summary_candidates(answer.sources)) if answer else 0
        self.row['answer'] = answer.text if answer else None
        self.row['citations'] = [asdict(item) for item in answer.sources] if answer else []
        if answer is None:
            status = 'fallback'
        elif answer.failed:
            status = 'failed'
        elif answer.insufficient:
            status = 'insufficient'
        elif sources and all(source.form_title for source in sources):
            status = 'form'
        else:
            status = 'verified'
        self.row['verification'] = status
        return answer


def summary_status(row):
    message = row['message']
    if row['summary_shown']:
        return 'shown'
    if row.get('summary'):
        return 'not_displayed'
    if 'Модель занята' in message:
        return 'queue_full_or_timeout'
    if 'Уточните' in message:
        return 'clarification'
    if 'context' not in row:
        return 'search_failed'
    if row['verification'] in ('insufficient', 'failed'):
        return row['verification']
    if not row['context']:
        return 'no_search_results'
    if row['verification'] != 'verified':
        return row['verification']
    if not row.get('summary_candidates'):
        return 'no_candidate'
    return 'no_summary'


def questions(suite):
    if suite == 'transfer':
        return json.loads(TRANSFER.read_text(encoding='utf-8'))
    if suite == 'selection':
        return json.loads(SELECTION.read_text(encoding='utf-8'))
    if suite == 'holdout':
        return json.loads(HOLDOUT.read_text(encoding='utf-8'))
    primary = json.loads(REPORT.read_text(encoding='utf-8'))
    if len(primary) != 48:
        raise ValueError(f'В исходном наборе прочитано {len(primary)} вопросов из 48')
    if suite == 'paraphrases':
        return [item for item in primary if item['number'] in (19, 39, 48)] + [
            {'number': n, 'question': q, 'mixed': n >= 143} for n, q in PARAPHRASES
        ]
    return primary


async def run(args, documents, word, extractor, output):
    with ExitStack() as stack:
        if getattr(args, 'persistent', False):
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            source = Path(getattr(args, 'documents', 'documents'))
            services = []
            for name in ('standard', 'mixed'):
                corpus = root / name
                shutil.copytree(source, corpus)
                if name == 'mixed':
                    synthetic_word(corpus, '__diagnostic_training_centre__.docx')
                    metadata_path = corpus / 'metadata.json'
                    metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
                    metadata['__diagnostic_training_centre__.docx'] = {'download_url': 'https://example.org/training-centre.docx'}
                    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
                store = PersistentStore(root / (name + '.sqlite3'), corpus)
                stack.callback(store.close)
                report = store.sync()
                if report.failed:
                    raise RuntimeError(f'Ошибка импорта: {report.failed}')
                services.append(SearchService(connection=store.connection, documents_provider=store.documents, entity_extractor=extractor))
            standard, mixed = services
        else:
            standard = SearchService(documents, entity_extractor=extractor)
            mixed = SearchService(documents + [word], entity_extractor=extractor)
            stack.callback(standard.connection.close)
            stack.callback(mixed.connection.close)
        return await _run_with_services(args, standard, mixed, output)


async def _run_with_services(args, standard, mixed, output):
    question_file = getattr(args, 'questions_file', None)
    rows = json.loads(Path(question_file).read_text(encoding='utf-8')) if question_file else questions(args.suite)
    if (not isinstance(rows, list) or any(not isinstance(item, dict) or type(item.get('number')) is not int
            or not isinstance(item.get('question'), str) or not item['question'].strip()
            or type(item.get('mixed')) is not bool or ('expected' in item and not isinstance(item['expected'], str))
            for item in rows) or len({item['number'] for item in rows}) != len(rows)):
        raise ValueError('Некорректный набор вопросов')
    subset = {int(n) for n in args.questions.split(',') if n}
    if subset.difference(item['number'] for item in rows):
        raise ValueError('В выбранном наборе нет всех запрошенных номеров')
    replay = None
    if args.replay is not None:
        opener = gzip.open if args.replay.suffix == '.gz' else open
        with opener(args.replay, 'rt', encoding='utf-8') as recording:
            replay = {row['number']: row for row in map(json.loads, recording)}
    recorder_kwargs = {}
    if getattr(args, 'context_size', None) is not None:
        recorder_kwargs['context_size'] = args.context_size
    if getattr(args, 'max_tokens', None) is not None:
        recorder_kwargs['max_tokens'] = args.max_tokens
    mode = getattr(args, 'mode', 'rag')
    if mode == 'rag_summary':
        recorder_kwargs['summary'] = True
    recorder = Recorder(args.model, args.gpu_layers, replay, **recorder_kwargs)
    dispatcher = create_dispatcher(recorder, answerer=recorder, default_mode=mode)
    bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')

    async def record_message(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            return True
        if not isinstance(method, SendMessage):
            return True
        if method.text == WAITING_MESSAGE:
            return Message.model_validate({
                'message_id': 1, 'date': 1700000000,
                'chat': {'id': method.chat_id, 'type': 'private'}, 'text': method.text,
            }, context={'bot': bot})
        recorder.row['messages'].append(method.text)
        recorder.row.setdefault('first_message_seconds', perf_counter() - recorder.dispatch_started)
        recorder.row['message'] = '\n\n'.join(recorder.row['messages'])

    bot.session.make_request = record_message

    async def dispatch(item):
        recorder.row = dict(item, model_seconds=None, model_input=None, model_response=None,
                            verified_ids=None, candidates=[], messages=[], message='', verification='fallback',
                            settings=getattr(args, 'effective_settings', {}))
        recorder.token_index = 0
        recorder.call_index = 0
        recorder.replay_error = None
        if replay is not None and (item['number'] not in replay or replay[item['number']].get('question') != item['question']):
            raise ValueError(f'Нет совпадающей записи, вопрос {item["number"]}')
        recorder.service = mixed if item['mixed'] else standard
        number = item['number']
        update = Update.model_validate({
            'update_id': number,
            'message': {'message_id': number, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'},
                        'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'text': item['question']},
        })
        start = perf_counter()
        recorder.dispatch_started = start
        await dispatcher.feed_update(bot, update)
        if recorder.replay_error is not None:
            raise recorder.replay_error
        recorder.row['total_seconds'] = perf_counter() - start
        if mode == 'rag_summary':
            recorder.row['summary_shown'] = bool(recorder.row.get('summary') and
                '<b>Краткий ответ</b>' in recorder.row['message'])
            recorder.row['summary_status'] = summary_status(recorder.row)
        if replay is not None and 'model_calls' in replay[item['number']]:
            if recorder.call_index != len(replay[item['number']]['model_calls']):
                raise ValueError(f'Число вызовов модели отличается, вопрос {item["number"]}')
        return recorder.row

    try:
        if replay is None:
            # Run one actual model invocation to let llama.cpp and GLiNER warm up.
            warmup = await dispatch({'number': 0, 'question': 'СТО 006: куда помещают объёмный программный код?', 'mixed': False})
            if warmup['model_response'] is None:
                raise RuntimeError('Модель не ответила на запрос прогрева')
        summary_counts = Counter()
        first_message_times = []
        for item in rows:
            if subset and item['number'] not in subset:
                continue
            row = await dispatch(item)
            if replay is not None:
                source = replay[row['number']]
                if (row['question'], row['model_input'], row['model_response']) != (
                    source['question'], source['model_input'], source['model_response']
                ):
                    raise ValueError(f'Запись отличается от прогона, вопрос {row["number"]}')
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
            output.flush()
            if mode == 'rag_summary':
                summary_counts[row['summary_status']] += 1
                if 'first_message_seconds' in row:
                    first_message_times.append(row['first_message_seconds'])
            print(row['number'], row['verification'], round(row['total_seconds'], 2), flush=True)
        if mode == 'rag_summary':
            print('Краткие ответы:', dict(summary_counts), flush=True)
            if first_message_times:
                ordered = sorted(first_message_times)
                p50 = ordered[math.ceil(len(ordered) * .5) - 1]
                p95 = ordered[math.ceil(len(ordered) * .95) - 1]
                print('Первое сообщение p50/p95:', round(p50, 2), round(p95, 2), flush=True)
    finally:
        try:
            await dispatcher.emit_shutdown()
        finally:
            await bot.session.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='JSONL или JSONL.GZ')
    parser.add_argument('model', type=Path)
    parser.add_argument('--mode', choices=('rag', 'rag_summary'), default='rag')
    parser.add_argument('--questions', default=os.environ.get('EVAL_QUESTIONS', ''))
    parser.add_argument('--suite', choices=('primary', 'paraphrases', 'transfer', 'holdout', 'selection'),
                        default='paraphrases' if os.environ.get('EVAL_PARAPHRASES') else 'primary')
    parser.add_argument('--gpu-layers', type=int)
    parser.add_argument('--context-size', type=int)
    parser.add_argument('--max-tokens', type=int)
    parser.add_argument('--persistent', action='store_true')
    parser.add_argument('--documents', type=Path)
    parser.add_argument('--env-file', type=Path, default=Path('.env'))
    parser.add_argument('--questions-file', type=Path)
    parser.add_argument('--candidate-limit', type=int, help='Одинаковый лимит кандидатов для всех вопросов')
    parser.add_argument('--replay', type=Path, help='Проверить сохранённые ответы при неизменном входе модели')
    args = parser.parse_args()
    if args.candidate_limit is not None and args.candidate_limit < 1:
        parser.error('--candidate-limit должен быть положительным')
    if args.replay is not None and args.replay.resolve() == args.output.resolve():
        parser.error('Для --replay укажите отдельный выходной файл')
    settings = load_settings(args.env_file)
    args.documents = args.documents or Path(settings.get('DOCUMENTS_PATH') or 'documents')
    args.gpu_layers = args.gpu_layers if args.gpu_layers is not None else int(settings.get('RAG_GPU_LAYERS', '-1'))
    args.context_size = args.context_size if args.context_size is not None else int(settings.get('RAG_CONTEXT_SIZE', rag.DEFAULT_CONTEXT_SIZE))
    args.max_tokens = args.max_tokens if args.max_tokens is not None else int(settings.get('RAG_MAX_TOKENS', rag.DEFAULT_MAX_TOKENS))
    args.effective_settings = {'context_size': args.context_size, 'max_tokens': args.max_tokens,
        'gpu_layers': args.gpu_layers, 'gliner_enabled': settings.get('GLINER_ENABLED', '1').lower() not in ('0', 'false', 'no'),
        'gliner_model': settings.get('GLINER_MODEL') or ('.models/gliner-multi-v2.1' if Path('.models/gliner-multi-v2.1/model.safetensors').is_file() else 'urchade/gliner_multi-v2.1'),
        'index': 'temporary_sqlite' if args.persistent else 'memory'}
    documents = load_documents(args.documents) if not args.persistent else []
    extractor = _load_extractor(settings)
    args.effective_settings.update(gliner_available=extractor is not None, model=str(args.model),
                                   seed=42, candidate_limit=args.candidate_limit or rag.MAX_PASSAGES)
    opener = gzip.open if args.output.suffix == '.gz' else open
    with ExitStack() as stack:
        if args.candidate_limit is not None:
            stack.enter_context(patch.object(rag, 'MAX_PASSAGES', args.candidate_limit))
            if hasattr(rag, 'FACT_PASSAGES'):
                stack.enter_context(patch.object(rag, 'FACT_PASSAGES', args.candidate_limit))
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        output = stack.enter_context(opener(args.output, 'wt', encoding='utf-8'))
        asyncio.run(run(args, documents, synthetic_word(Path(directory)), extractor, output))


if __name__ == '__main__':
    main()
