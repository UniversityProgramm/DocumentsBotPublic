"""Update the persistent search index without restarting the bot."""
import logging
from time import perf_counter

from .config import load_settings
from .logging_setup import configure_logging, elapsed_ms, event, import_counts
from .core.storage import PersistentStore, format_pdf_warning


def main() -> int:
    settings = load_settings()
    configure_logging(settings)
    logger = logging.getLogger(__name__)
    start = perf_counter()
    event(logger, 'import', 'started')
    store = PersistentStore(settings.get('INDEX_PATH') or 'documents.sqlite3', settings.get('DOCUMENTS_PATH') or 'documents')
    try:
        report = store.sync()
    finally:
        store.close()
    event(logger, 'import', 'failed' if report.failed else 'ok', elapsed_ms(start), counts=import_counts(report))
    print(f'Добавлено: {len(report.imported)}; обновлено: {len(report.updated)}; без изменений: {len(report.unchanged)}; удалено: {len(report.deleted)}; ошибок: {len(report.failed)}')
    for doc_id, warning in report.pdf_warnings.items():
        print(f'Предупреждение для {doc_id}: {format_pdf_warning(warning)}')
    return 1 if report.failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
