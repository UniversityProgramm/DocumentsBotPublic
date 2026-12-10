from concurrent.futures import ThreadPoolExecutor

from documents_bot.core.models import Chunk, Document
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore


def test_search_can_run_off_the_async_event_loop(tmp_path):
    from docx import Document as WordDocument
    root = tmp_path / 'docs'
    root.mkdir()
    doc = WordDocument()
    doc.add_paragraph('практика')
    doc.save(root / 'practice.docx')
    store = PersistentStore(tmp_path / 'index.sqlite3', root)
    try:
        store.sync()
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        with ThreadPoolExecutor(max_workers=2) as pool:
            searches = [pool.submit(service.search, 'практика') for _ in range(4)]
            assert all(future.result()[0].id == 'practice.docx' for future in searches)
    finally:
        store.close()
