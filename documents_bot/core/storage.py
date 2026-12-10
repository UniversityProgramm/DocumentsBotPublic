"""Persistent SQLite FTS index with atomic, incremental document updates."""
import hashlib
import json
import logging
import unicodedata
import re
from collections import Counter
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from filelock import FileLock

from .importer import load_document, read_metadata, validate_metadata, validate_unique_document_paths
from .models import Chunk, Document, Form, TableSnapshot

logger = logging.getLogger(__name__)
WORD_EXTRACTION_VERSION = 5
PDF_EXTRACTION_VERSION = 3


def _normalize(text: str) -> str:
    # This is the same normalization as the search index/query normalization.
    return unicodedata.normalize('NFC', text).lower().replace('ё', 'е')


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _document_snapshot(path: Path):
    with path.open('rb') as stream, tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode='w+b') as snapshot:
        before = os.fstat(stream.fileno())
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            snapshot.write(block)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError('Файл изменился в процессе чтения')
        snapshot.seek(0)
        yield digest.hexdigest(), snapshot


@dataclass
class SyncReport:
    imported: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    pdf_warnings: dict[str, 'PdfCoverageWarning'] = field(default_factory=dict)


@dataclass(frozen=True)
class PdfCoverageWarning:
    total_pages: int
    text_page_count: int
    previous_text_page_count: int | None
    empty_pages: tuple[int, ...]
    lost_text_pages: tuple[int, ...]
    changed_text_pages: tuple[int, ...] = ()


def format_pdf_warning(warning: PdfCoverageWarning, *, max_pages: int | None = None) -> str:
    def pages(values: tuple[int, ...]) -> str:
        shown = values if max_pages is None else values[:max_pages]
        description = ', '.join(map(str, shown))
        if len(shown) < len(values):
            description += f' (показано {len(shown)} из {len(values)})'
        return description

    parts = []
    if warning.empty_pages:
        parts.append(f'Нет извлекаемого текста на страницах ({len(warning.empty_pages)}): {pages(warning.empty_pages)}.')
    if warning.lost_text_pages:
        parts.append(f'Текст больше не найден для ранее текстовых страниц ({len(warning.lost_text_pages)}): {pages(warning.lost_text_pages)}.')
    if warning.changed_text_pages:
        parts.append(f'Заметно изменился извлечённый текст на страницах ({len(warning.changed_text_pages)}): {pages(warning.changed_text_pages)}.')
    coverage = f'Страниц с текстом: {warning.text_page_count} из {warning.total_pages}'
    if warning.previous_text_page_count is not None:
        coverage += f'; ранее: {warning.previous_text_page_count}'
    parts.append(coverage + '.')
    return ' '.join(parts)


def _pdf_warning(row, current_pages=None) -> PdfCoverageWarning | None:
    if row is None:
        return None
    total, count, previous, empty, lost, changed = row
    if (type(total) is not int or total < 0 or type(count) is not int or not 0 <= count <= total
            or (previous is not None and (type(previous) is not int or previous < 0))):
        raise ValueError('Некорректные данные покрытия PDF')
    def pages(raw, bounded):
        values = json.loads(raw)
        if (not isinstance(values, list) or any(type(x) is not int or x < 1
                or (bounded and x > total) for x in values) or len(values) != len(set(values))):
            raise ValueError('Некорректные страницы покрытия PDF')
        return tuple(sorted(values))
    empty, lost, changed = pages(empty, True), pages(lost, False), pages(changed, True)
    if (count + len(empty) != total or set(empty) & set(changed)
            or (lost and (previous is None or len(lost) > previous))
            or (current_pages is not None and (len(current_pages) != count
                or set(empty) & current_pages or set(lost) & current_pages
                or not set(changed) <= current_pages))):
        raise ValueError('Несогласованные данные покрытия PDF')
    warning = PdfCoverageWarning(total, count, previous, empty, lost, changed)
    return warning if empty or lost or changed else None


def _changed_pdf_pages(old, chunks):
    new = {}
    for chunk in chunks:
        if chunk.page is not None:
            new.setdefault(chunk.page, []).append(chunk.text)
    changed = []
    for page in old.keys() & new.keys():
        first = Counter(re.findall(r'[^\W_]+', _normalize(' '.join(old[page]))))
        second = Counter(re.findall(r'[^\W_]+', _normalize(' '.join(new[page]))))
        if max(sum(first.values()), sum(second.values())) and sum((first & second).values()) * 2 < max(sum(first.values()), sum(second.values())):
            changed.append(page)
    return sorted(changed)


def _snapshot_checksum(digest: str, tables: list) -> str:
    payload = json.dumps({'source_digest': digest, 'tables': tables}, ensure_ascii=False,
                         sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _encode_table_snapshots(tables: tuple[TableSnapshot, ...], digest: str) -> str:
    data = [asdict(table) for table in tables]
    return json.dumps({'version': 1, 'source_digest': digest, 'tables': data,
                       'sha256': _snapshot_checksum(digest, data)}, ensure_ascii=False)


def _read_table_snapshots(raw: str | None, expected_digest: str | None) -> tuple[TableSnapshot, ...] | None:
    if raw is None:
        return None
    try:
        envelope = json.loads(raw)
        if (not isinstance(envelope, dict) or set(envelope) != {'version', 'source_digest', 'tables', 'sha256'}
                or type(envelope['version']) is not int or envelope['version'] != 1
                or not isinstance(expected_digest, str) or envelope['source_digest'] != expected_digest
                or not isinstance(envelope['tables'], list)
                or envelope['sha256'] != _snapshot_checksum(expected_digest, envelope['tables'])):
            return None
        data = envelope['tables']
        if not isinstance(data, list):
            return None
        result = []
        for index, item in enumerate(data, 1):
            rows, outside = item['rows'], item['outside_text']
            if (type(item['table_index']) is not int or item['table_index'] != index
                    or type(item['complete']) is not bool or not isinstance(rows, list)
                    or any(not isinstance(row, list) or not all(isinstance(cell, str) for cell in row) for row in rows)
                    or type(item['header_rows']) is not int or not 0 <= item['header_rows'] <= len(rows)
                    or not isinstance(outside, list) or not all(isinstance(text, str) for text in outside)):
                return None
            if item['complete'] and (not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows)):
                return None
            result.append(TableSnapshot(index, tuple(tuple(row) for row in rows), item['header_rows'],
                                        tuple(outside), item['complete']))
        return tuple(result)
    except (ValueError, KeyError, TypeError):
        return None


def _chunk_structure(raw):
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        for key in ('headers', 'cells'):
            if not isinstance(data.get(key), list) or not all(isinstance(value, str) for value in data[key]):
                return None
        header_cells = data.get('header_cells', [])
        if (not isinstance(header_cells, list) or any(not isinstance(row, list)
                or not all(isinstance(value, str) for value in row) for row in header_cells)):
            return None
        if any(type(data.get(key)) is not int or data[key] < 1 for key in ('table_index', 'table_row')):
            return None
        return data
    except (ValueError, TypeError):
        return None


def _structures(connection):
    valid, corrupt = {}, set()
    for rowid, doc_id, raw in connection.execute('SELECT chunk_rowid, document_id, data FROM chunk_structure'):
        data = _chunk_structure(raw)
        if data is None:
            logger.warning('Повреждена структура фрагмента документа')
            corrupt.add(doc_id)
        else:
            valid[rowid] = data
    return valid, corrupt


class PersistentStore:
    def __init__(self, index_path: str | Path, documents_path: str | Path):
        self.index_path = Path(index_path)
        self.documents_path = Path(documents_path)
        self.lock = FileLock(str(self.index_path.resolve()) + '.lock')
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.index_path), timeout=30, check_same_thread=False)
        self.connection.execute('PRAGMA journal_mode=WAL')
        with self.lock:
            self.connection.execute('CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, title TEXT NOT NULL, aliases TEXT NOT NULL, download_url TEXT, digest TEXT NOT NULL)')
            self.connection.execute("CREATE TABLE IF NOT EXISTS document_forms (document_id TEXT PRIMARY KEY, forms TEXT NOT NULL)")
            self.connection.execute('CREATE TABLE IF NOT EXISTS extraction_versions (document_id TEXT PRIMARY KEY, version INTEGER NOT NULL)')
            self.connection.execute("CREATE TABLE IF NOT EXISTS pdf_coverage (document_id TEXT PRIMARY KEY, total_pages INTEGER NOT NULL, text_pages INTEGER NOT NULL, previous_text_pages INTEGER, empty_pages TEXT NOT NULL, lost_text_pages TEXT NOT NULL, changed_text_pages TEXT NOT NULL DEFAULT '[]')")
            self.connection.execute('CREATE TABLE IF NOT EXISTS chunk_structure (chunk_rowid INTEGER PRIMARY KEY, document_id TEXT NOT NULL, data TEXT NOT NULL)')
            self.connection.execute('CREATE TABLE IF NOT EXISTS table_snapshots (document_id TEXT PRIMARY KEY, data TEXT NOT NULL)')
            self.connection.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(title, aliases, text, document_id UNINDEXED, page UNINDEXED, original UNINDEXED, tokenize='unicode61')")
            columns = {row[1] for row in self.connection.execute('PRAGMA table_info(pdf_coverage)')}
            if 'changed_text_pages' not in columns:
                self.connection.execute("ALTER TABLE pdf_coverage ADD COLUMN changed_text_pages TEXT NOT NULL DEFAULT '[]'")
            self.connection.commit()

    def close(self):
        self.connection.close()

    def documents(self) -> dict[str, Document]:
        rows = self.connection.execute('SELECT id, title, aliases, download_url, digest FROM documents').fetchall()
        forms_by_id = {doc_id: json.loads(forms) for doc_id, forms in
                       self.connection.execute('SELECT document_id, forms FROM document_forms')}
        document_digests = {row[0]: row[4] for row in rows}
        tables_by_id = {doc_id: _read_table_snapshots(data, document_digests.get(doc_id)) for doc_id, data in
                        self.connection.execute('SELECT document_id, data FROM table_snapshots')}
        chunks_by_id = {row[0]: [] for row in rows}
        structures, corrupt = _structures(self.connection)
        for doc_id in corrupt:
            tables_by_id[doc_id] = None
        for rowid, doc_id, page, text in self.connection.execute('SELECT rowid, document_id, page, original FROM chunks ORDER BY rowid'):
            if doc_id in chunks_by_id:
                info = structures.get(rowid, {})
                chunks_by_id[doc_id].append(Chunk(doc_id, text, page, tuple(info.get('headers', ())),
                                                   tuple(info.get('cells', ())), info.get('table_index'),
                                                   info.get('table_row'), rowid,
                                                   tuple(tuple(row) for row in info.get('header_cells', ()))))
        return {doc_id: Document(doc_id, title, tuple(json.loads(aliases)), url, tuple(chunks_by_id[doc_id]),
                                 tuple(Form(form['title'], tuple(form['aliases']), form['page'], form['level'])
                                       for form in forms_by_id.get(doc_id, [])),
                                 tables_by_id.get(doc_id))
                for doc_id, title, aliases, url, _ in rows}

    def sync(self) -> SyncReport:
        # Serialize the whole read/parse/write cycle across CLI, bot and processes.
        with self.lock:
            return self._sync()

    def sync_document(self, document_id: str) -> SyncReport:
        relative = Path(document_id)
        if (not document_id or relative.is_absolute() or '..' in relative.parts
                or (self.documents_path / relative).resolve().is_relative_to(self.documents_path.resolve()) is False
                or relative.suffix.lower() not in {'.pdf', '.docx'} or relative.name.startswith('~$')):
            raise ValueError('Некорректный ID документа')
        with self.lock:
            return self._sync(document_id=relative.as_posix())

    def _sync(self, document_id: str | None = None) -> SyncReport:
        root = self.documents_path
        if not root.is_dir():
            raise FileNotFoundError(f'Папка документов не найдена: {root}')
        metadata = read_metadata(root)
        existing = {row[0]: row[1:] for row in self.connection.execute('SELECT id, title, aliases, download_url, digest FROM documents')}
        canonical_existing = {}
        for existing_id in existing:
            canonical_existing.setdefault(unicodedata.normalize('NFC', existing_id), []).append(existing_id)
        existing_forms = dict(self.connection.execute('SELECT document_id, forms FROM document_forms'))
        _, corrupt_structures = _structures(self.connection)
        versions = dict(self.connection.execute('SELECT document_id, version FROM extraction_versions'))
        table_snapshots = {doc_id: _read_table_snapshots(data, existing.get(doc_id, (None, None, None, None))[3]) for doc_id, data in
                           self.connection.execute('SELECT document_id, data FROM table_snapshots')}
        coverage = {row[0]: row[1:] for row in self.connection.execute(
            'SELECT document_id, total_pages, text_pages, previous_text_pages, empty_pages, lost_text_pages, changed_text_pages FROM pdf_coverage')}
        indexed_pages = {}
        for doc_id, page in self.connection.execute('SELECT DISTINCT document_id, page FROM chunks WHERE page IS NOT NULL'):
            indexed_pages.setdefault(doc_id, set()).add(int(page))
        report = SyncReport()
        found = set()
        def fail_on_walk_error(error):
            raise error

        # Complete the directory scan before updates or deletion.  A failed scan
        # must not make documents in an inaccessible directory look deleted.
        scanned = []
        for parent, directories, filenames in os.walk(root, onerror=fail_on_walk_error):
            directories.sort()
            scanned.extend(Path(parent) / name for name in filenames)
        validate_unique_document_paths(root, scanned)
        paths = [root / document_id] if document_id is not None else scanned
        for path in sorted(paths):
            if path.suffix.lower() not in {'.pdf', '.docx'} or path.name.startswith('~$'):
                continue
            doc_id = path.relative_to(root).as_posix()
            found.add(doc_id)
            try:
                if not path.is_file():
                    raise OSError('Обнаруженный файл недоступен')
                with _document_snapshot(path) as (digest, snapshot):
                    info = validate_metadata(path, doc_id, metadata.get(doc_id, {}))
                    aliases = json.dumps(info['aliases'], ensure_ascii=False)
                    forms = json.dumps(info['forms'], ensure_ascii=False)
                    prior = existing.get(doc_id)
                    same_file = prior is not None and prior[3] == digest
                    extraction_version = WORD_EXTRACTION_VERSION if path.suffix.lower() == '.docx' else PDF_EXTRACTION_VERSION
                    is_pdf = path.suffix.lower() == '.pdf'
                    try:
                        stored_warning = _pdf_warning(coverage.get(doc_id), indexed_pages.get(doc_id, set())) if is_pdf else None
                        invalid_coverage = is_pdf and doc_id not in coverage
                    except (ValueError, TypeError):
                        stored_warning = None
                        invalid_coverage = True
                    needs_reextract = (doc_id in corrupt_structures or versions.get(doc_id) != extraction_version
                                       or invalid_coverage
                                       or (not is_pdf and table_snapshots.get(doc_id) is None))
                    if (same_file and not needs_reextract and (prior[0], prior[1], prior[2]) == (info['title'], aliases, info['download_url'])
                            and existing_forms.get(doc_id, '[]') == forms):
                        warning = stored_warning
                        report.unchanged.append(doc_id)
                        if warning is not None:
                            report.pdf_warnings[doc_id] = warning
                        continue
                    # When only metadata changes, retain prior successfully extracted chunks.
                    empty_pages: list[int] = []
                    if same_file and not needs_reextract:
                        document = None
                    elif is_pdf:
                        document = load_document(path, root, info, pdf_empty_pages=empty_pages, source=snapshot)
                    else:
                        document = load_document(path, root, info, source=snapshot)
                    coverage_row = coverage.get(doc_id)
                    with self.connection:
                        self.connection.execute('INSERT INTO documents (id, title, aliases, download_url, digest) VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET title=excluded.title, aliases=excluded.aliases, download_url=excluded.download_url, digest=excluded.digest',
                                                (doc_id, info['title'], aliases, info['download_url'], digest))
                        self.connection.execute('INSERT INTO document_forms (document_id, forms) VALUES (?, ?) ON CONFLICT(document_id) DO UPDATE SET forms=excluded.forms',
                                                (doc_id, forms))
                        if document is None:
                            self.connection.execute('UPDATE chunks SET title=?, aliases=? WHERE document_id=?', (_normalize(info['title']), _normalize(' '.join(info['aliases'])), doc_id))
                        else:
                            self.connection.execute('DELETE FROM table_snapshots WHERE document_id=?', (doc_id,))
                            if document.table_snapshots is not None:
                                self.connection.execute('INSERT INTO table_snapshots (document_id, data) VALUES (?, ?)',
                                                        (doc_id, _encode_table_snapshots(document.table_snapshots, digest)))
                            if is_pdf:
                                old_pages = {}
                                for old_page, old_text in self.connection.execute(
                                        'SELECT page, original FROM chunks WHERE document_id=? AND page IS NOT NULL', (doc_id,)):
                                    old_pages.setdefault(int(old_page), []).append(old_text)
                                previous_pages = set(old_pages)
                                text_pages = {chunk.page for chunk in document.chunks if chunk.page is not None}
                                lost_pages = sorted(previous_pages - text_pages)
                                coverage_row = (len(text_pages) + len(empty_pages), len(text_pages),
                                                len(previous_pages) if prior else None,
                                                json.dumps(sorted(empty_pages)), json.dumps(lost_pages),
                                                json.dumps(_changed_pdf_pages(old_pages, document.chunks)))
                                _pdf_warning(coverage_row, text_pages)
                            self.connection.execute('DELETE FROM chunk_structure WHERE document_id=?', (doc_id,))
                            self.connection.execute('DELETE FROM chunks WHERE document_id=?', (doc_id,))
                            for chunk in document.chunks:
                                indexed = ' '.join((*chunk.table_headers, chunk.text))
                                cursor = self.connection.execute('INSERT INTO chunks (title, aliases, text, document_id, page, original) VALUES (?, ?, ?, ?, ?, ?)',
                                    (_normalize(document.title), _normalize(' '.join(document.aliases)), _normalize(indexed), doc_id, chunk.page, chunk.text))
                                if chunk.table_index is not None:
                                    data = {'headers': chunk.table_headers, 'cells': chunk.table_cells,
                                            'header_cells': chunk.table_header_cells,
                                            'table_index': chunk.table_index, 'table_row': chunk.table_row}
                                    self.connection.execute('INSERT INTO chunk_structure (chunk_rowid, document_id, data) VALUES (?, ?, ?)',
                                                            (cursor.lastrowid, doc_id, json.dumps(data, ensure_ascii=False)))
                            self.connection.execute('INSERT INTO extraction_versions (document_id, version) VALUES (?, ?) ON CONFLICT(document_id) DO UPDATE SET version=excluded.version',
                                                    (doc_id, extraction_version))
                            if is_pdf:
                                self.connection.execute('INSERT INTO pdf_coverage (document_id, total_pages, text_pages, previous_text_pages, empty_pages, lost_text_pages, changed_text_pages) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(document_id) DO UPDATE SET total_pages=excluded.total_pages, text_pages=excluded.text_pages, previous_text_pages=excluded.previous_text_pages, empty_pages=excluded.empty_pages, lost_text_pages=excluded.lost_text_pages, changed_text_pages=excluded.changed_text_pages',
                                                        (doc_id, *coverage_row))
                    (report.updated if prior else report.imported).append(doc_id)
                    warning = _pdf_warning(coverage_row)
                    if warning is not None:
                        report.pdf_warnings[doc_id] = warning
            except Exception:
                logger.error('Не удалось обновить документ')
                report.failed.append(doc_id)
                # Preserve the last successful index entry when the same file
                # name changes only in Unicode representation and import fails.
                found.update(canonical_existing.get(unicodedata.normalize('NFC', doc_id), ()))
        if document_id is None:
            deleted = sorted(set(existing) - found)
        elif report.imported or report.updated or report.unchanged:
            deleted = sorted(set(canonical_existing.get(unicodedata.normalize('NFC', document_id), ())) - {document_id})
        else:
            deleted = []
        if deleted:
            with self.connection:
                self.connection.executemany('DELETE FROM chunks WHERE document_id=?', ((doc_id,) for doc_id in deleted))
                self.connection.executemany('DELETE FROM chunk_structure WHERE document_id=?', ((doc_id,) for doc_id in deleted))
                self.connection.executemany('DELETE FROM table_snapshots WHERE document_id=?', ((doc_id,) for doc_id in deleted))
                self.connection.executemany('DELETE FROM extraction_versions WHERE document_id=?', ((doc_id,) for doc_id in deleted))
                self.connection.executemany('DELETE FROM pdf_coverage WHERE document_id=?', ((doc_id,) for doc_id in deleted))
                self.connection.executemany('DELETE FROM document_forms WHERE document_id=?', ((doc_id,) for doc_id in deleted))
                self.connection.executemany('DELETE FROM documents WHERE id=?', ((doc_id,) for doc_id in deleted))
            report.deleted.extend(deleted)
        return report
