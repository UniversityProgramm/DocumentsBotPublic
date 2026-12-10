import asyncio
import logging
import os
from pathlib import Path
from time import perf_counter

from .ai.entities import GLiNEREntityExtractor
from .ai.rag import DEFAULT_CONTEXT_SIZE, DEFAULT_MAX_TOKENS, RAGAnswerer
from .core.search import SearchService
from .core.storage import PersistentStore, format_pdf_warning
from .telegram.handlers import bot_commands, create_dispatcher
from .core.upload import ImportService
from .startup import ensure_corpus_safe
from .logging_setup import event, elapsed_ms, import_counts

logger = logging.getLogger(__name__)


def _admin_ids(value: str) -> set[int]:
    try:
        ids = {int(part.strip()) for part in value.split(',') if part.strip()}
        if any(user_id <= 0 for user_id in ids):
            raise ValueError
        return ids
    except ValueError as exc:
        raise ValueError('ADMIN_TELEGRAM_IDS должен содержать числовые ID пользователей через запятую') from exc


def _rag_int(name: str, default: int, settings=None) -> int:
    try:
        return int((os.environ if settings is None else settings).get(name, str(default)))
    except ValueError as exc:
        raise ValueError(f'{name} должен быть целым числом') from exc


def _load_extractor(settings=None):
    settings = os.environ if settings is None else settings
    if settings.get('GLINER_ENABLED', '1').lower() in ('0', 'false', 'no'):
        return None
    local_model = Path('.models/gliner-multi-v2.1')
    model = settings.get('GLINER_MODEL') or (str(local_model) if (local_model / 'model.safetensors').is_file() else 'urchade/gliner_multi-v2.1')
    try:
        extractor = GLiNEREntityExtractor.from_pretrained(model)
        logger.info('GLiNER загружен')
        return extractor
    except Exception:
        logger.error('GLiNER недоступен; используется обычный поиск')
        return None


async def run_application(settings, *, answerer_factory=RAGAnswerer, store_factory=PersistentStore,
                          search_factory=SearchService, dispatcher_factory=create_dispatcher,
                          extractor_loader=_load_extractor):
    token = settings.get('TELEGRAM_BOT_TOKEN')
    if not token:
        raise SystemExit('Укажите TELEGRAM_BOT_TOKEN в .env или переменных окружения')
    from aiogram import Bot
    from aiogram.exceptions import TelegramAPIError
    from aiogram.types import BotCommand

    directory = Path(settings.get('DOCUMENTS_PATH') or 'documents')
    index_path = Path(settings.get('INDEX_PATH') or 'documents.sqlite3')
    admin_ids = _admin_ids(settings.get('ADMIN_TELEGRAM_IDS', ''))
    model_path = settings.get('RAG_MODEL_PATH')
    answerer = (answerer_factory(model_path,
                            context_size=_rag_int('RAG_CONTEXT_SIZE', DEFAULT_CONTEXT_SIZE, settings),
                            max_tokens=_rag_int('RAG_MAX_TOKENS', DEFAULT_MAX_TOKENS, settings),
                            gpu_layers=_rag_int('RAG_GPU_LAYERS', 0, settings),
                            include_summary=True)
                if model_path else None)
    started = perf_counter()
    event(logger, 'startup', 'started')
    ensure_corpus_safe(index_path, directory)
    store = store_factory(index_path, directory)
    bot = None
    warmup_task = None
    try:
        report = store.sync()
        event(logger, 'import', 'failed' if report.failed else 'ok', elapsed_ms(started), counts=import_counts(report))
        logger.info('Индекс обновлён: добавлено %s, обновлено %s, ошибок %s', len(report.imported), len(report.updated), len(report.failed))
        for doc_id, warning in report.pdf_warnings.items():
            logger.warning('Обнаружено предупреждение о покрытии PDF')
        extractor = await asyncio.to_thread(extractor_loader, settings)
        service = search_factory(connection=store.connection, documents_provider=store.documents, entity_extractor=extractor)

        event(logger, 'search_ready', 'ok', elapsed_ms(started))
        upload_service = ImportService(directory, index_path)

        bot = Bot(token=token)
        dispatcher = dispatcher_factory(service, answerer=answerer, upload_service=upload_service, admin_ids=admin_ids,
                                       require_mode_selection=True)
        try:
            await bot.set_my_commands([BotCommand(command=name, description=description)
                                       for name, description in bot_commands(answerer is not None)])
        except TelegramAPIError:
            logger.warning('Не удалось зарегистрировать команды Telegram')
        if answerer is not None:
            async def warm_model():
                warm_started = perf_counter()
                try:
                    if not await asyncio.to_thread(answerer.warmup):
                        logger.warning('Прогрев модели не удался; доступен поиск источников')
                        event(logger, 'warmup', 'fallback', elapsed_ms(warm_started))
                    else:
                        event(logger, 'warmup', 'ok', elapsed_ms(warm_started))
                except Exception:
                    logger.error('Прогрев модели не удался; доступен поиск источников')
                    event(logger, 'warmup', 'fallback', elapsed_ms(warm_started))

            warmup_task = asyncio.create_task(warm_model())
        await dispatcher.start_polling(bot)
    finally:
        if warmup_task is not None:
            await warmup_task
        if bot is not None:
            await bot.session.close()
        store.close()
        event(logger, 'shutdown', 'ok', elapsed_ms(started))
