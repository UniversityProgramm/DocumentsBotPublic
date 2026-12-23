import asyncio
import html
import io
import logging
import secrets
import time
from dataclasses import replace

from ..logging_setup import elapsed_ms, event
from ..core.models import SearchResult
from ..core.storage import format_pdf_warning
from ..core.scenario import clarification_kind, CLARIFICATIONS, select_answer, select_documents
from ..ai.queue import RAGQueue
from ..ai.rag import INSUFFICIENT_INFORMATION
from .uploads import MAX_UPLOAD_BYTES, UploadError, UploadResult

logger = logging.getLogger(__name__)
START_MESSAGE = ('Здравствуйте! Напишите вопрос о документах университета. Например, '
                 '«Что должно быть в дневнике практики?»\n\n'
                 'Бот может дать неполный или неверный ответ. Сверяйте важные сведения с оригиналом документа')
CLARIFY_QUERY = 'Уточните тему или название документа.'
NOT_FOUND = 'Документы не найдены. ' + CLARIFY_QUERY
WAITING_MESSAGE = 'Ищу ответ в документах…'
MESSAGE_LIMIT = 4096


def bot_commands(rag_enabled: bool):
    commands = [('start', 'Начать работу'), ('help', 'Показать справку'),
                ('search', 'Найти документ')]
    if rag_enabled:
        commands.append(('mode', 'Выбрать режим ответа'))
    return commands


def _message_length(text: str) -> int:
    # Count the entire HTML payload conservatively, in UTF-16 code units.
    return len(text.encode('utf-16-le')) // 2


def format_results(results: list[SearchResult], *, include_excerpt: bool = True) -> str:
    if not results:
        return NOT_FOUND
    messages = []
    for result in results:
        lines = [f'<b>{html.escape(result.title)}</b>']
        if include_excerpt:
            lines.extend(html.escape(header) for header in result.table_headers)
            lines.append(html.escape(result.excerpt))
        if result.page is not None:
            lines.append(f'Страница: {result.page}')
        if result.download_url:
            lines.append(f'<a href="{html.escape(result.download_url, quote=True)}">Открыть документ</a>')
        else:
            lines.append('Ссылка пока недоступна')
        messages.append('\n'.join(lines))
    return '\n\n'.join(messages)


def _url_parts(url: str) -> list[str]:
    parts = []
    current = ''
    length = 0
    for char in url:
        escaped = html.escape(char)
        size = _message_length(escaped)
        if length + size > 3500:
            parts.append(current)
            current, length = '', 0
        current += escaped
        length += size
    if current:
        parts.append(current)
    return [f'Ссылка, часть {i}/{len(parts)}:\n{part}' for i, part in enumerate(parts, 1)]


def _plain_text_blocks(text: str) -> list[str]:
    """Split escaped text without breaking an HTML entity or a Unicode character."""
    blocks, current, length = [], [], 0
    for char in text:
        escaped = html.escape(char)
        size = _message_length(escaped)
        if length + size > MESSAGE_LIMIT:
            blocks.append(''.join(current))
            current, length = [], 0
        current.append(escaped)
        length += size
    if current:
        blocks.append(''.join(current))
    return blocks


def _source_blocks(result: SearchResult, *, include_excerpt: bool = True,
                   first_limit: int = MESSAGE_LIMIT) -> list[str]:
    card = format_results([result], include_excerpt=include_excerpt)
    if _message_length(card) <= first_limit:
        return [card]

    # Keep a rule and its conditions intact. If one excerpt itself cannot fit,
    # show its location and explicitly say that the excerpt was omitted.
    title = result.title
    if len(title) > 256:
        title = title[:256] + '… (название сокращено)'
    lines = [f'<b>{html.escape(title)}</b>']
    if result.page is not None:
        lines.append(f'Страница: {result.page}')
    metadata = '\n'.join(lines)
    contents = []
    if include_excerpt:
        contents.extend(html.escape(header) for header in result.table_headers)
        contents.append(html.escape(result.excerpt))
    link = (f'<a href="{html.escape(result.download_url, quote=True)}">Открыть документ</a>'
            if result.download_url else 'Ссылка пока недоступна')
    complete = '\n'.join([metadata, *contents, link])
    if _message_length(complete) <= first_limit:
        return [complete]
    # Keep a complete excerpt with its location; move the whole link to a
    # later block when only their combination exceeds the available space.
    evidence = '\n'.join([metadata, *contents])
    if _message_length(evidence) <= first_limit:
        if _message_length(link) <= MESSAGE_LIMIT:
            return [evidence, link]
        return [evidence, *_url_parts(result.download_url)]
    omitted = '\n'.join([metadata, 'Выдержка не помещается в сообщение; откройте документ.'])
    if _message_length(link) <= MESSAGE_LIMIT:
        return [omitted, link]
    return [omitted, *_url_parts(result.download_url)]


def _pack_messages(blocks: list[str]) -> list[str]:
    messages = []
    current = ''
    for block in blocks:
        if block.startswith('Ссылка, часть '):
            if current:
                messages.append(current)
                current = ''
            messages.append(block)
            continue
        combined = f'{current}\n\n{block}' if current else block
        if _message_length(combined) > MESSAGE_LIMIT:
            if current:
                messages.append(current)
            current = block
        else:
            current = combined
    if current:
        messages.append(current)
    return messages


def _result_messages(results: list[SearchResult], *, include_excerpt: bool = True) -> list[str]:
    if not results:
        return [NOT_FOUND]
    return _pack_messages([block for result in results
                           for block in _source_blocks(result, include_excerpt=include_excerpt)])


def _timeout_search_results(results: list[SearchResult]) -> list[SearchResult]:
    """Use a complete original fragment when a search snippet was cut off."""
    complete = []
    for result in results:
        fragment = (result.fragment or '').strip()
        if (result.excerpt.endswith('…') and fragment and len(fragment) <= 2400
                and fragment.endswith(('.', '!', '?', '»'))
                and not result.continuation and not result.table_cells):
            result = replace(result, excerpt=fragment)
        complete.append(result)
    return complete


def create_dispatcher(search_service, *, answerer=None, upload_service=None, admin_ids=(), default_mode='sources', require_mode_selection=False):
    from aiogram import Dispatcher, F
    from aiogram.filters import Command, CommandStart
    from aiogram.types import (LinkPreviewOptions, Message, InlineKeyboardButton, InlineKeyboardMarkup,
                               KeyboardButton, ReplyKeyboardMarkup, ReplyKeyboardRemove)

    if default_mode not in ('sources', 'rag', 'rag_summary'):
        raise ValueError('Unknown answer mode')

    dispatcher = Dispatcher()
    rag_queue = RAGQueue() if answerer is not None else None
    if rag_queue is not None:
        dispatcher.shutdown.register(rag_queue.close)
    allowed_users = frozenset(admin_ids)
    modes = {}
    mode_versions = {}
    selecting = set()
    pending_questions = {}
    request_versions = {}
    labels = {'sources': 'Только источники', 'rag': 'Выдержки из документов',
              'rag_summary': 'Краткий ответ + выдержки'}

    def available_modes():
        return ['sources'] + (['rag'] if answerer is not None else []) + (
            ['rag_summary'] if answerer is not None and getattr(answerer, 'summary_enabled', False) else [])

    def reply_keyboard():
        return ReplyKeyboardMarkup(keyboard=[[KeyboardButton(text=labels[mode])] for mode in available_modes()],
                                   resize_keyboard=True, is_persistent=True, one_time_keyboard=False,
                                   input_field_placeholder='Выберите режим ответа')

    def menu_rows(message, user=None):
        rows = [('Поиск', 'menu:search')]
        if answerer is not None:
            rows.append(('Режим ответа', 'menu:mode'))
        user = user or message.from_user
        if message.chat.type == 'private' and user and user.id in allowed_users and upload_service is not None:
            rows.append(('Добавить документ', 'menu:upload'))
        return rows

    def needs_selection(message):
        return (require_mode_selection and answerer is not None and message.chat.type == 'private'
                and message.from_user is not None and message.from_user.id not in modes)

    async def show_selection(message):
        selecting.add(message.from_user.id)
        await message.answer('Выберите режим ответа', reply_markup=reply_keyboard())

    def mode_for(user):
        if answerer is None:
            return 'sources'
        return modes.get(user.id, default_mode) if user else default_mode

    def keyboard(rows):
        return InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text=text, callback_data=data)] for text, data in rows])

    async def show_mode(message, user):
        if answerer is None:
            await message.answer('Режим RAG недоступен. Используются только источники.')
        elif message.chat.type == 'private':
            selecting.add(user.id)
            await message.answer('Текущий режим: ' + labels[mode_for(user)] + '\nВыберите режим ответа',
                                 reply_markup=reply_keyboard())
        else:
            await message.answer('Текущий режим: ' + labels[mode_for(user)],
                                 reply_markup=keyboard([(labels[mode], 'mode:' + mode) for mode in available_modes()]))

    @dispatcher.message(CommandStart())
    async def start(message: Message):
        if needs_selection(message):
            await show_selection(message)
            return
        await message.answer(START_MESSAGE + '\n\nТекущий режим: ' + labels[mode_for(message.from_user)],
                             reply_markup=keyboard(menu_rows(message)))

    @dispatcher.message(Command('help'))
    async def help_command(message: Message):
        commands = '\n'.join(f'/{name} — {description}' for name, description in bot_commands(answerer is not None))
        await message.answer(commands + '\n\nНапишите вопрос о документах, например: «Что должно быть в дневнике практики?»')

    @dispatcher.message(Command('search'))
    async def search_command(message: Message):
        await message.answer('Напишите вопрос или название документа.')

    @dispatcher.message(Command('mode'))
    async def mode_command(message: Message):
        if message.from_user is not None:
            await show_mode(message, message.from_user)

    @dispatcher.callback_query(F.data.in_({'menu:search', 'menu:upload', 'menu:mode', 'mode:sources', 'mode:rag', 'mode:rag_summary'}))
    async def menu(callback):
        message = callback.message
        requested = callback.data.removeprefix('mode:') if callback.data.startswith('mode:') else None
        valid = requested in available_modes() if requested else False
        user_id = callback.from_user.id
        if valid:
            modes[user_id] = requested
            mode_versions[user_id] = mode_versions.get(user_id, 0) + 1
        version = mode_versions.get(user_id)
        await callback.answer()
        if message is None:
            return
        if requested:
            if not valid:
                await message.answer('Этот режим ответа недоступен.')
            elif mode_versions.get(user_id) == version:
                if message.chat.type == 'private' and user_id in selecting:
                    selecting.discard(user_id)
                    await message.answer('Режим ответа: ' + labels[requested] + '\nНапишите вопрос',
                                         reply_markup=ReplyKeyboardRemove())
                    await message.answer('Меню', reply_markup=keyboard(menu_rows(message, callback.from_user)))
                else:
                    await message.answer('Режим ответа: ' + labels[requested])
        elif callback.data == 'menu:search':
            await message.answer('Напишите вопрос или название документа.')
        elif callback.data == 'menu:upload':
            if upload_service is None or user_id not in allowed_users or message.chat.type != 'private':
                await message.answer('Недостаточно прав для добавления документов.')
            else:
                await message.answer('Отправьте PDF или DOCX до 20 МиБ. Для прямой ссылки укажите в подписи только URL http:// или https://.')
        else:
            await show_mode(message, callback.from_user)

    @dispatcher.message(F.document)
    async def upload(message: Message):
        if upload_service is None or message.from_user is None or message.from_user.id not in allowed_users:
            await message.answer('Недостаточно прав для добавления документов.')
            return
        document = message.document
        if document.file_size is not None and document.file_size > MAX_UPLOAD_BYTES:
            await message.answer('Файл превышает 20 МиБ.')
            return
        try:
            buffer = io.BytesIO()
            await message.bot.download(document, destination=buffer)
            result = await asyncio.to_thread(upload_service, document.file_name or '', buffer.getvalue(), message.caption)
            name = result.filename if isinstance(result, UploadResult) else result
            response = f'Документ {name} добавлен в поиск.'
            if isinstance(result, UploadResult) and result.pdf_warning is not None:
                response += '\n\nПредупреждение: ' + format_pdf_warning(result.pdf_warning, max_pages=20)
        except UploadError as exc:
            await message.answer(str(exc))
            return
        except Exception:
            logger.error('Не удалось загрузить документ')
            await message.answer('Не удалось загрузить документ. Проверьте файл и попробуйте снова.')
            return
        try:
            await message.answer(response)
        except Exception:
            logger.warning('Документ импортирован, но подтверждение не отправлено')
            event(logger, 'import_confirmation', 'failed')

    async def respond_to_search(message: Message, mode, question, *, key, version):
        if request_versions.get(key) != version:
            return
        use_rag = answerer is not None and mode in ('rag', 'rag_summary')
        retrieve_rules = (getattr(search_service, 'retrieve_for_answer', None)
                          if mode == 'rag_summary' and getattr(answerer, 'summary_enabled', False)
                          and getattr(answerer, 'answer_retrieved', None) else None)
        search = search_service.retrieve if use_rag else search_service.search
        try:
            results = await asyncio.to_thread(search, question)
        except Exception:
            logger.error('Не удалось выполнить поиск')
            await message.answer('Не удалось выполнить поиск из-за технического сбоя. Попробуйте позже.')
            return 'failed'
        clarification = clarification_kind(question, results)
        if request_versions.get(key) != version:
            return
        if clarification:
            spec = CLARIFICATIONS[clarification]
            token = secrets.token_urlsafe(9)
            rows = [(option.label, f'clarify:{token}:{option.id}') for option in spec.options]
            reply = await message.answer(spec.question, reply_markup=keyboard(rows))
            if request_versions.get(key) == version:
                pending_questions[key] = (question, time.monotonic(), reply.message_id, token, spec)
            else:
                try:
                    await reply.edit_reply_markup(reply_markup=None)
                except Exception:
                    logger.warning('Не удалось убрать устаревшие кнопки уточнения')
            return
        documents = select_documents(results)
        response = format_results(documents)
        responses = [response] if _message_length(response) <= MESSAGE_LIMIT else _result_messages(documents)
        if use_rag and (results or retrieve_rules is not None):
            selected = await select_answer(question, results, mode, answerer, rag_queue, retrieve_rules=retrieve_rules)
            generated, sources, summary = selected.generated, selected.sources, selected.summary
            insufficient, failed, overloaded = selected.insufficient, selected.failed, selected.overloaded
            confirmed = False
            blocks = []
            if not generated:
                if overloaded:
                    # These are search results, not independently verified
                    # answer sources. Keep the whole bounded original rule.
                    responses = _result_messages(_timeout_search_results(documents))
                notice = ('Модель занята. Показаны результаты поиска.' if overloaded else
                          'Не удалось сформировать краткий ответ. Показаны результаты поиска.'
                          if mode == 'rag_summary' else
                          'Не удалось сформировать ответ. Показаны результаты поиска.')
                combined = notice + '\n\n' + responses[0]
                if _message_length(combined) <= MESSAGE_LIMIT:
                    responses[0] = combined
                else:
                    responses.insert(0, notice)
            if generated:
                if insufficient and (mode != 'rag_summary' or generated == INSUFFICIENT_INFORMATION):
                    generated = f'{generated}\n{CLARIFY_QUERY}'
                cited = {(source.id, source.page): source for source in sources}
                if insufficient or failed:
                    cards = format_results(documents, include_excerpt=failed) if documents else ''
                    if cards:
                        heading = 'Показаны результаты поиска.' if failed else '<b>Результаты поиска</b>'
                        cards = heading + '\n\n' + cards
                else:
                    cards = format_results(list(cited.values()), include_excerpt=False) if cited else response
                candidate = f'{html.escape(generated)}\n\n{cards}' if cards else html.escape(generated)
                verified_excerpts = tuple(source for source in selected.verified_excerpt_sources
                                          if source in sources and source.excerpt.strip())
                if mode == 'rag_summary' and (insufficient or failed) and verified_excerpts:
                    blocks = [*_plain_text_blocks(generated), '<b>Подтверждённые выдержки</b>']
                    blocks.extend(block for source in verified_excerpts for block in _source_blocks(source))
                    responses = _pack_messages(blocks)
                elif not (insufficient or failed) and sources:
                    supporting = selected.summary_sources if summary else ()
                    if supporting and all(source in sources for source in supporting):
                        ordered = [source for source in sources if source in supporting]
                        ordered.extend(source for source in sources if source not in supporting)
                    else:
                        supporting = sources
                        ordered = sources
                    blocks = [block for source in ordered for block in _source_blocks(source)]
                    notice = selected.notice
                    if notice and not (mode == 'rag_summary' and summary):
                        blocks.append(html.escape(notice) if _message_length(html.escape(notice)) <= MESSAGE_LIMIT
                                      else 'Дополнительное пояснение не помещается в сообщение.')
                    responses = _pack_messages(blocks)
                    confirmed = all(source.excerpt.strip() and html.escape(source.excerpt) in '\n'.join(_source_blocks(source))
                                    for source in supporting)
                elif _message_length(candidate) <= MESSAGE_LIMIT:
                    responses = [candidate]
                elif (insufficient or failed) and _message_length(html.escape(generated)) <= MESSAGE_LIMIT:
                    blocks = [html.escape(generated)]
                    if documents:
                        blocks.append('Показаны результаты поиска.' if failed else '<b>Результаты поиска</b>')
                        blocks.extend(block for document in documents
                                      for block in _source_blocks(document, include_excerpt=failed))
                    responses = _pack_messages(blocks)
                else:
                    logger.warning('Ответ с источниками не помещается в сообщение; показаны источники')
            if mode == 'rag_summary':
                if summary and confirmed:
                    heading = '<b>Краткий ответ</b>\n\n' + html.escape(summary)
                    prefix = heading + '\n\n<b>Выдержки из документов</b>\n\n'
                    available = MESSAGE_LIMIT - _message_length(prefix)
                    first_blocks = _source_blocks(ordered[0], first_limit=available)
                    first = prefix + first_blocks[0]
                    if (available > 0 and ordered[0].excerpt.strip()
                            and html.escape(ordered[0].excerpt) in first_blocks[0]
                            and _message_length(first) <= MESSAGE_LIMIT):
                        rest = [*first_blocks[1:],
                                *(block for source in ordered[1:] for block in _source_blocks(source))]
                        if selected.notice:
                            notice = html.escape(selected.notice)
                            rest.append(notice if _message_length(notice) <= MESSAGE_LIMIT
                                        else 'Дополнительное пояснение не помещается в сообщение.')
                        responses = _pack_messages([first, *rest])
                    else:
                        # The complete evidence may fit in a separate message
                        # even when it cannot fit beside the summary. Do not
                        # discard an already confirmed answer in that case.
                        if _message_length(heading) <= MESSAGE_LIMIT:
                            rest = [block for source in ordered for block in _source_blocks(source)]
                            if selected.notice:
                                notice = html.escape(selected.notice)
                                rest.append(notice if _message_length(notice) <= MESSAGE_LIMIT
                                            else 'Дополнительное пояснение не помещается в сообщение.')
                            responses = _pack_messages([heading, '<b>Выдержки из документов</b>', *rest])
                        else:
                            confirmed = False
                if (generated and not (insufficient or failed) and not (summary and confirmed)
                        and not selected.notice):
                    responses = _pack_messages(['Не удалось сформировать краткий ответ.', *responses])
        for response in responses:
            if request_versions.get(key) != version:
                return
            await message.answer(response, parse_mode='HTML', link_preview_options=LinkPreviewOptions(is_disabled=True))

    @dispatcher.message(F.text)
    async def search_message(message: Message):
        user = message.from_user
        if message.chat.type == 'private' and user is not None:
            requested = next((mode for mode in available_modes() if labels[mode] == message.text), None)
            if requested and (needs_selection(message) or user.id in selecting):
                modes[user.id] = requested
                mode_versions[user.id] = mode_versions.get(user.id, 0) + 1
                selecting.discard(user.id)
                await message.answer('Режим ответа: ' + labels[requested] + '\nНапишите вопрос',
                                     reply_markup=ReplyKeyboardRemove())
                await message.answer('Меню', reply_markup=keyboard(menu_rows(message)))
                return
            if needs_selection(message):
                await show_selection(message)
                return
        if user is None:
            return
        key = (message.chat.id, user.id)
        pending = pending_questions.get(key)
        if (pending and time.monotonic() - pending[1] <= 300 and message.reply_to_message
                and message.reply_to_message.message_id == pending[2]):
            await message.answer('Выберите вариант с помощью кнопки под вопросом.')
            return
        pending_questions.pop(key, None)
        version = request_versions.get(key, 0) + 1
        request_versions[key] = version
        mode = mode_for(user)
        question = message.text
        await run_search(message, mode, question, key, version)

    @dispatcher.callback_query(F.data.startswith('clarify:'))
    async def clarify(callback):
        message = callback.message
        if message is None or callback.from_user is None:
            await callback.answer()
            return
        key = (message.chat.id, callback.from_user.id)
        pending = pending_questions.get(key)
        parts = callback.data.split(':')
        option = None
        if pending and len(parts) == 3 and parts[1] == pending[3]:
            option = next((item for item in pending[4].options if item.id == parts[2]), None)
        if (not pending or not option or message.message_id != pending[2]
                or time.monotonic() - pending[1] > 300):
            await callback.answer('Уточнение недействительно или устарело.')
            return
        pending_questions.pop(key, None)
        version = request_versions.get(key, 0) + 1
        request_versions[key] = version
        question = pending[0] + ' ' + option.search_value
        mode = mode_for(callback.from_user)
        await callback.answer()
        try:
            await message.edit_reply_markup(reply_markup=None)
        except Exception:
            logger.warning('Не удалось убрать кнопки уточнения')
        await run_search(message, mode, question, key, version)

    async def run_search(message, mode, question, key, version):
        from aiogram.exceptions import TelegramAPIError
        waiting = None
        started = time.perf_counter()
        result = 'failed'
        try:
            try:
                waiting = await message.answer(WAITING_MESSAGE)
            except TelegramAPIError:
                logger.warning('Не удалось отправить сообщение об ожидании')
            result = await respond_to_search(message, mode, question, key=key, version=version) or 'ok'
        except asyncio.CancelledError:
            result = 'cancelled'
            raise
        finally:
            event(logger, 'request', result, elapsed_ms(started))
            if isinstance(waiting, Message):
                try:
                    await waiting.delete()
                except TelegramAPIError:
                    logger.warning('Не удалось удалить сообщение об ожидании')

    return dispatcher
