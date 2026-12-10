"""Сохранение документов, присланных уполномоченными пользователями."""
import json
import logging
from time import perf_counter
import os
import tempfile
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .storage import PdfCoverageWarning, PersistentStore
from ..logging_setup import event, elapsed_ms, import_counts

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_UPLOAD_LOCK = threading.Lock()


class UploadError(ValueError):
    pass


@dataclass(frozen=True)
class UploadResult:
    filename: str
    pdf_warning: PdfCoverageWarning | None = None


def _atomic_write(path: Path, data: bytes) -> None:
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def save_uploaded_document(directory, filename, content, download_url, synchronize, *, include_warning=False):
    """Сохранить новый файл и метаданные; при ошибке импорта откатить оба.

    synchronize должен вернуть отчёт, в поле failed которого находятся ID
    документов с ошибкой. Существующие документы не перезаписываются.
    """
    root = Path(directory)
    if not root.is_dir():
        raise UploadError('Папка документов не найдена.')
    if not filename or filename in ('.', '..') or '/' in filename or '\\' in filename or Path(filename).name != filename or Path(filename).suffix.lower() not in ('.pdf', '.docx') or filename.startswith('~$'):
        raise UploadError('Допустимы только имена файлов PDF и DOCX без пути.')
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise UploadError('Файл пуст или превышает 20 МиБ.')
    url = (download_url or '').strip()
    if url:
        try:
            parts = urlsplit(url)
            if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username is not None or parts.password is not None or any(c.isspace() for c in url):
                raise ValueError('invalid URL')
        except ValueError as exc:
            raise UploadError('Укажите прямую ссылку http:// или https://.') from exc
    path = root / filename
    metadata_path = root / 'metadata.json'
    with _UPLOAD_LOCK:
        old_metadata = metadata_path.read_bytes() if metadata_path.exists() else None
        try:
            metadata = json.loads(old_metadata.decode('utf-8-sig')) if old_metadata is not None else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UploadError('Не удалось прочитать metadata.json.') from exc
        if not isinstance(metadata, dict):
            raise UploadError('metadata.json должен содержать объект.')
        canonical_name = unicodedata.normalize('NFC', filename)
        if path.exists() or any(unicodedata.normalize('NFC', item.name) == canonical_name
                                for item in root.iterdir()):
            raise UploadError('Файл с таким именем уже существует.')
        if any(unicodedata.normalize('NFC', key) == canonical_name for key in metadata):
            raise UploadError('Метаданные для файла с таким именем уже существуют.')
        created = False
        try:
            with path.open('xb') as stream:
                created = True
                stream.write(content)
            metadata[filename] = {'download_url': url} if url else {}
            _atomic_write(metadata_path, (json.dumps(metadata, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
            report = synchronize()
            if filename in report.failed:
                raise UploadError('Документ не удалось импортировать; он не добавлен.')
        except Exception as exc:
            if created:
                path.unlink(missing_ok=True)
                if old_metadata is None:
                    metadata_path.unlink(missing_ok=True)
                else:
                    _atomic_write(metadata_path, old_metadata)
            if isinstance(exc, UploadError):
                raise
            raise UploadError('Не удалось сохранить или импортировать документ.') from exc
    if include_warning:
        return UploadResult(filename, getattr(report, 'pdf_warnings', {}).get(filename))
    return filename


class ImportService:
    """Save an incoming document and update its index as one operation."""

    def __init__(self, directory, index_path):
        self.directory = Path(directory)
        self.index_path = Path(index_path)

    def __call__(self, filename, content, url):
        started = perf_counter()
        store = PersistentStore(self.index_path, self.directory)
        report_holder = []
        try:
            with store.lock:
                def synchronize():
                    report = store.sync_document(filename)
                    report_holder.append(report)
                    if (filename not in report.imported + report.updated + report.unchanged
                            or filename in report.failed):
                        raise ValueError('Документ не импортирован')
                    return report
                result = save_uploaded_document(self.directory, filename, content, url, synchronize,
                                                include_warning=True)
                event(logger, 'import', 'ok', elapsed_ms(started), counts=import_counts(report_holder[0]))
                return result
        except Exception:
            event(logger, 'import', 'failed', elapsed_ms(started),
                  counts=import_counts(report_holder[0]) if report_holder else None)
            raise
        finally:
            store.close()
