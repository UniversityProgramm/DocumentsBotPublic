"""Сценарий поиска и выбора подтверждённого ответа, без Telegram."""
import asyncio
import logging
import re
from dataclasses import dataclass
from functools import partial

import snowballstemmer

from .search import QUESTION_WORDS, STOP_WORDS, education_levels, normalize, standard_revisions
from ..ai.queue import RAGQueueFull
from ..ai.rag import GroundedAnswer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClarificationOption:
    id: str
    label: str
    search_value: str


@dataclass(frozen=True)
class Clarification:
    question: str
    options: tuple[ClarificationOption, ...]


CLARIFICATIONS = {
    'level': Clarification('Уточните уровень образования: ВО или СПО?', (
        ClarificationOption('vo', 'ВО', 'ВО'),
        ClarificationOption('spo', 'СПО', 'СПО'),
    )),
    'report': Clarification('Уточните, о каком отчёте идёт речь?', (
        ClarificationOption('practice', 'По практике', 'по практике'),
        ClarificationOption('laboratory', 'По лабораторной работе', 'по лабораторной работе'),
    )),
}


def clarification_kind(question, results):
    normalized = normalize(question)
    needs_report_type = bool(results and re.fullmatch(
        r'\s*(?:(?:как|что|какие|должно|должны|быть|входит|содержать|содержится|состав|раздел\w*|в|нужно|правильно|можно|оформить|оформлять|оформление|правила|требования|к|для|отчет\w*)[\s?!.]*)+',
        normalized) and re.search(r'\bотчет\w*\b', normalized))
    practice = bool(re.search(r'\bпрактик\w*\b', normalized))
    # A shared rule is recognised only when the relevant passage itself
    # identifies both levels, or expressly applies to all students.
    scopes = [set(result.education_scope or ()) for result in results]
    stemmer = snowballstemmer.stemmer('russian')
    meaningful = {stemmer.stemWord(word) for word in re.findall(r'[^\W_]+', normalized)
                  if word not in QUESTION_WORDS and word not in STOP_WORDS
                  and not word.startswith('практик')}
    def relevant(result):
        text = normalize(result.fragment or result.excerpt)
        words = stemmer.stemWords(re.findall(r'[^\W_]+', text))
        return bool(meaningful.intersection(words)) and bool(re.search(r'\bпрактик\w*\b', text))

    shared_rule = any(relevant(result) and (
        {'ВО', 'СПО'} <= (set(result.education_scope or ()) |
                           education_levels(result.fragment or result.excerpt))
        or (not result.education_scope and re.search(
            r'\b(?:все(?:х|м)?\s+обучающ\w*|для\s+всех\s+студент\w*)\b',
            normalize(result.fragment or result.excerpt))
            and re.search(r'\bпрактик\w*\b', normalize(result.fragment or result.excerpt))))
        for result in results)
    needs_level = bool(practice and not education_levels(question) and not standard_revisions(question)
                       and any(scopes) and not shared_rule)
    return 'report' if needs_report_type else 'level' if needs_level else None


def select_documents(results):
    by_document = {}
    for result in results:
        by_document.setdefault((result.id, result.page) if result.form_title else result.id, result)
    documents = []
    ordinary_count = 0
    for result in by_document.values():
        if not result.form_title:
            if ordinary_count >= 3:
                continue
            ordinary_count += 1
        documents.append(result)
    return documents


@dataclass(frozen=True)
class AnswerSelection:
    generated: str | None
    sources: tuple
    summary: str | None
    insufficient: bool
    failed: bool
    overloaded: bool
    notice: str = ""
    summary_sources: tuple = ()


async def select_answer(question, results, mode, answerer, rag_queue):
    sources = ()
    insufficient = False
    failed = False
    overloaded = False
    summary = None
    answer = None
    try:
        answer_with_sources = getattr(answerer, 'answer_with_sources', None)
        prepare = getattr(answerer, 'prepare_answer', None)
        prepared = (await asyncio.to_thread(prepare, question, results)
                    if prepare is not None else None)
        if isinstance(prepared, GroundedAnswer):
            answer = prepared
            generated, sources = (answer.text, answer.sources) if answer else (None, ())
            summary = getattr(answer, 'summary', None) if answer else None
            insufficient = bool(answer and getattr(answer, 'insufficient', False))
            failed = bool(answer and getattr(answer, 'failed', False))
        elif prepared is not None:
            generate = answerer.answer_prepared
            if getattr(answerer, 'summary_enabled', False):
                generate = partial(generate, allow_summary=(mode == 'rag_summary'))
            answer = await rag_queue.run(generate, question, results, prepared)
            generated, sources = (answer.text, answer.sources) if answer else (None, ())
            summary = getattr(answer, 'summary', None) if answer else None
            insufficient = bool(answer and getattr(answer, 'insufficient', False))
            failed = bool(answer and getattr(answer, 'failed', False))
        elif answer_with_sources is None:
            generated = await rag_queue.run(answerer.answer, question, results)
            sources = ()
        else:
            answer = await rag_queue.run(answer_with_sources, question, results)
            generated, sources = (answer.text, answer.sources) if answer else (None, ())
            summary = getattr(answer, 'summary', None) if answer else None
            insufficient = bool(answer and getattr(answer, 'insufficient', False))
            failed = bool(answer and getattr(answer, 'failed', False))
    except (RAGQueueFull, asyncio.TimeoutError):
        overloaded = True
        generated = None
    except Exception:
        logger.error('Генерация ответа недоступна; показаны источники')
        generated = None
    return AnswerSelection(generated, tuple(sources), summary, insufficient, failed, overloaded,
                           getattr(answer, "notice", ""), getattr(answer, "summary_sources", ()))


def should_combine_clarification(question, kind, replied):
    short_level = kind == 'level' and bool(education_levels(question)) and len(question.split()) <= 4
    short_type = kind == 'report' and len(question.split()) <= 4 and bool(re.search(
        r'\b(?:практик\w*|лаборатор\w*|лаб[аыуеой]*|курсов\w*|диплом\w*)\b', normalize(question)))
    return replied or short_level or short_type
