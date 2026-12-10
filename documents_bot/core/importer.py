import json
import logging
import re
import unicodedata
from pathlib import Path

from docx import Document as WordDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from .models import Chunk, Document, Form, TableSnapshot

logger = logging.getLogger(__name__)
LIMIT = 1000
PDF_SPACE_ARTIFACT = re.compile(r'(?<=[А-Яа-яЁё])[ \t]+(?=[А-Яа-яЁё])|(?<=[\w)»])[ \t]+(?=[.,;:!?])')
PDF_SEPARATE_WORDS = frozenset('а без бы в во до для же за и их из или к ко ли либо мы на над не ни но о об он от по под при с со те то у вы'.split())
# A line break alone cannot distinguish a printed hyphenation from a
# compound word.  Only join a complete, distinctive participle ending after
# a vowel; leave other cases (including hyphenated compounds) untouched.
PDF_PARTICIPLE_HYPHENATION = re.compile(
    r'(?<![А-Яа-яЁё-])([А-Яа-яЁё]{3,}[аеёиоуыэюяАЕЁИОУЫЭЮЯ])-[ \t]*\r?\n[ \t]*'
    r'(м(?:ый|ая|ое|ые|ого|ому|ую|ой|ыми|ых|ым))\b(?!-)')


def _split_long(text: str, limit: int):
    """Prefer sentence endings, then whitespace; hard-split only as needed."""
    while len(text) > limit:
        prefix = text[:limit + 1]
        sentences = list(re.finditer(r'[.!?…]["»\')\]]*(?=\s)', prefix))
        if sentences:
            cut = sentences[-1].end()
        else:
            cut = max((m.start() for m in re.finditer(r'\s+', prefix)), default=-1)
            if cut <= 0:
                cut = limit
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def split_paragraphs(paragraphs, limit: int = LIMIT) -> list[str]:
    if limit < 1:
        raise ValueError('limit must be positive')
    chunks = []
    current = ''
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for part in _split_long(paragraph, limit):
            if current and len(current) + 2 + len(part) > limit:
                chunks.append(current)
                current = ''
            current = f'{current}\n\n{part}' if current else part
    if current:
        chunks.append(current)
    return chunks


def _repair_pdf_spacing(text: str, layout: str) -> str:
    """Use layout only to remove spaces in uniquely aligned unchanged text."""
    positions = [match.start() for match in re.finditer(r'\S', layout)]
    compact = ''.join(layout[index] for index in positions)
    if not compact:
        return text

    lines = []
    for line in text.splitlines(keepends=True):
        chars = ''.join(char for char in line if not char.isspace())
        start = compact.find(chars) if len(chars) >= 12 else -1
        if start < 0 or compact.find(chars, start + 1) >= 0:
            lines.append(line)
            continue

        def repair(match):
            before = sum(not char.isspace() for char in line[:match.start()]) - 1
            left = start + before
            if before >= 0 and left + 1 < len(positions) and positions[left] + 1 == positions[left + 1]:
                first = re.search(r'[А-Яа-яЁё]+$', line[:match.start()])
                second = re.match(r'[А-Яа-яЁё]+', line[match.end():])
                if first and second:
                    a, b = first.group().lower(), second.group().lower()
                    # Preserve a short uppercase abbreviation after a
                    # preposition even if layout extraction glued them.
                    if (a in {'в', 'к', 'с', 'у', 'о', 'из', 'на', 'по', 'через', 'для'}
                            and len(second.group()) == 2 and second.group().isupper()):
                        return match.group()
                    if ((a in PDF_SEPARATE_WORDS and (len(b) > 2 or b in PDF_SEPARATE_WORDS or a in {'не', 'ни'}))
                            or (b in PDF_SEPARATE_WORDS and len(a) > 2)):
                        return match.group()
                return ''
            return match.group()

        lines.append(PDF_SPACE_ARTIFACT.sub(repair, line))
    return ''.join(lines)


def _pdf_chunks(path: Path, document_id: str, empty_pages: list[int] | None = None, *, source=None):
    reader = PdfReader(source if source is not None else path)
    for page_number, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ''
        if not text.strip():
            logger.warning('На странице PDF нет извлекаемого текста')
            if empty_pages is not None:
                empty_pages.append(page_number)
            continue
        try:
            layout = page.extract_text(extraction_mode='layout') or ''
        except Exception:
            logger.warning('Не удалось проверить пробелы на странице PDF')
        else:
            text = _repair_pdf_spacing(text, layout)
        # Do this before collapsing line breaks into spaces; a hyphen within
        # a line is part of the original text and must remain intact.
        text = PDF_PARTICIPLE_HYPHENATION.sub(r'\1\2', text)
        # Keep a marked footnote separate from the preceding unfinished rule.
        text = re.sub(r'\n[ \t]*([*\uf02a][ \t]*[^\n]+)[ \t\r\n]*$', r'\n\n\1', text)
        paragraphs = [re.sub(r'\s*\n\s*', ' ', p).strip() for p in re.split(r'\n\s*\n', text)]
        for part in split_paragraphs(paragraphs):
            yield Chunk(document_id, part, page_number)


def _word_paragraphs(path: Path):
    for block in WordDocument(path).iter_inner_content():
        if isinstance(block, Paragraph):
            yield block.text
        elif isinstance(block, Table):
            for row in block.rows:
                yield ' | '.join(cell.text.strip() for cell in row.cells if cell.text.strip())


def _word_blocks(document, document_id):
    """Walk supported block content controls in the same order as the body."""
    ns = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    warned = set()
    def warn(kind):
        if kind not in warned:
            logger.warning('Пропущен неподдерживаемый элемент DOCX')
            warned.add(kind)
    def walk(parent):
        for node in parent:
            tag = node.tag
            if tag == ns + 'p':
                if node.xpath('.//w:sdt'):
                    warn('w:sdt')
                yield Paragraph(node, document._body)
            elif tag == ns + 'tbl':
                if node.xpath('.//w:sdt'):
                    warn('w:sdt')
                yield Table(node, document._body)
            elif tag == ns + 'sdt':
                contents = [child for child in node if child.tag == ns + 'sdtContent']
                if len(contents) != 1:
                    warn('w:sdt')
                else:
                    yield from walk(contents[0])
            elif tag == ns + 'sectPr':
                continue
            elif any(child.tag in (ns + 't', ns + 'tbl') for child in node.iter()):
                warn('w:' + tag.split('}')[-1] if isinstance(tag, str) else 'unknown')
    return list(walk(document._element.body))


def _word_chunks(blocks, document_id: str):
    """Keep table grid positions and only use Word's explicit header markers."""
    paragraphs = []
    table_index = 0
    def flush():
        parts = [Chunk(document_id, part) for part in split_paragraphs(paragraphs)]
        paragraphs.clear()
        return parts

    for block in blocks:
        if isinstance(block, Paragraph):
            paragraphs.append(block.text)
            continue
        if not isinstance(block, Table):
            continue
        yield from flush()
        table_index += 1
        rows = list(block.rows)
        cells = [tuple([''] * row.grid_cols_before + [cell.text.strip() for cell in row.cells]
                       + [''] * row.grid_cols_after) for row in rows]
        # Merged grids need a richer model of spans; retain grid cells but do
        # not assert header-to-column correspondence for them.
        merged = bool(block._tbl.xpath('.//w:gridSpan | .//w:vMerge'))
        headers = []
        for row, values in zip(rows, cells):
            marker = row._tr.trPr
            flag = marker is not None and any(
                el.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val') in (None, '1', 'true', 'on')
                for el in marker.xpath('./w:tblHeader'))
            if not flag:
                break
            headers.append(' | '.join(values))
        width = len(cells[0]) if cells else 0
        safe_headers = (tuple(headers) if headers and not merged and width == len(block.columns) and width
                        and all(len(row) == width for row in cells)
                        and sum(map(len, headers)) <= LIMIT else ())
        for index, values in enumerate(cells):
            text = ' | '.join(values)
            if not any(values):
                continue
            parts = list(_split_long(text, LIMIT))
            attached = safe_headers if index >= len(headers) and len(parts) == 1 else ()
            for part in parts:
                yield Chunk(document_id, part, table_headers=attached, table_cells=values,
                            table_index=table_index, table_row=index + 1,
                            table_header_cells=tuple(cells[:len(headers)]) if attached else ())
    yield from flush()


def _word_table_snapshots(document, blocks) -> tuple[TableSnapshot, ...]:
    """Record all rows; mark unrecognised Word structures as incomplete.

    This deliberately supports only a narrow subset of Word XML. Even a
    complete snapshot is not a semantic interpretation of a table.
    """
    tables = [block for block in blocks if isinstance(block, Table)]
    outside = tuple(block.text.strip() for block in blocks
                    if isinstance(block, Paragraph) and block.text.strip())
    # A whitelist avoids treating nested tables, fields, comments, drawings,
    # links, merged cells and unknown XML as completely represented text.
    word_ns = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    allowed = {'body', 'sectPr', 'pgSz', 'pgMar', 'cols', 'docGrid', 'p',
               'r', 't', 'tbl', 'tblPr', 'tblW', 'tblLook', 'tblGrid',
               'gridCol', 'tr', 'trPr', 'tblHeader', 'tc', 'tcPr', 'tcW'}
    known_body = all(isinstance(node.tag, str) and node.tag.startswith(word_ns)
                     and node.tag[len(word_ns):] in allowed
                     for node in document._element.body.iter())
    results = []
    for number, table in enumerate(tables, 1):
        rows = list(table.rows)
        cells = tuple(tuple([''] * row.grid_cols_before + [cell.text.strip() for cell in row.cells]
                            + [''] * row.grid_cols_after) for row in rows)
        header_rows = 0
        for row in rows:
            marker = row._tr.trPr
            flag = marker is not None and any(
                el.get(word_ns + 'val') in (None, '1', 'true', 'on')
                for el in marker.xpath('./w:tblHeader'))
            if not flag:
                break
            header_rows += 1
        width = len(cells[0]) if cells else 0
        complete = (known_body and len(tables) == 1 and bool(width)
                    and not table._tbl.xpath('.//w:tbl')
                    and width == len(table.columns) and all(len(row) == width for row in cells))
        results.append(TableSnapshot(number, cells, header_rows, outside, complete))
    return tuple(results)


class _MetadataByPath(dict):
    """Match canonically equivalent Unicode paths without changing document IDs."""

    def __init__(self, values):
        super().__init__(values)
        self._canonical_paths = {}
        for path in values:
            canonical = unicodedata.normalize('NFC', path)
            if canonical in self._canonical_paths:
                raise ValueError('Неоднозначные пути в metadata.json после нормализации Unicode')
            self._canonical_paths[canonical] = path

    def __missing__(self, path):
        candidate = self._canonical_paths.get(unicodedata.normalize('NFC', path))
        if candidate is not None:
            return super().__getitem__(candidate)
        raise KeyError(path)

    def get(self, path, default=None):
        try:
            return self[path]
        except KeyError:
            return default


def read_metadata(directory: str | Path) -> dict:
    root = Path(directory)
    metadata_file = root / 'metadata.json'
    metadata = json.loads(metadata_file.read_text(encoding='utf-8-sig')) if metadata_file.exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError('metadata.json должен содержать объект с относительными путями')
    return _MetadataByPath(metadata)


def validate_unique_document_paths(root: Path, paths) -> None:
    seen = set()
    for path in paths:
        if path.suffix.lower() not in {'.pdf', '.docx'} or path.name.startswith('~$'):
            continue
        canonical = unicodedata.normalize('NFC', path.relative_to(root).as_posix())
        if canonical in seen:
            raise ValueError('Неоднозначные имена документов после нормализации Unicode')
        seen.add(canonical)


def validate_metadata(path: Path, document_id: str, info: dict) -> dict:
    if not isinstance(info, dict) or not isinstance(info.get('aliases', []), list) or not all(isinstance(a, str) for a in info.get('aliases', [])):
        raise ValueError(f'Некорректные метаданные документа: {document_id}')
    if not isinstance(info.get('title', path.stem), str) or not (info.get('download_url') is None or isinstance(info['download_url'], str)):
        raise ValueError(f'Некорректные метаданные документа: {document_id}')
    forms = info.get('forms', [])
    if not isinstance(forms, list):
        raise ValueError(f'Некорректные формы документа: {document_id}')
    for form in forms:
        if (not isinstance(form, dict) or not isinstance(form.get('title'), str)
                or not form['title'].strip() or not isinstance(form.get('aliases'), list)
                or not form['aliases'] or not all(isinstance(alias, str) and alias.strip() for alias in form['aliases'])
                or type(form.get('page')) is not int or form['page'] < 1
                or form.get('level') not in ('ВО', 'СПО', 'ВО и СПО')):
            raise ValueError(f'Некорректная форма документа: {document_id}')
    return {'title': info.get('title') or path.stem, 'aliases': info.get('aliases', []),
            'download_url': info.get('download_url') or None, 'forms': forms}


def load_document(path: Path, root: Path, info: dict, *, pdf_empty_pages: list[int] | None = None, source=None) -> Document:
    """Read one document; raise on failure or empty text, so callers can retain old data."""
    document_id = path.relative_to(root).as_posix()
    info = validate_metadata(path, document_id, info)
    if path.suffix.lower() == '.pdf':
        chunks = tuple(_pdf_chunks(path, document_id, pdf_empty_pages, source=source))
        tables = None
    elif path.suffix.lower() == '.docx':
        word = WordDocument(source if source is not None else path)
        blocks = _word_blocks(word, document_id)
        chunks = tuple(_word_chunks(blocks, document_id))
        tables = _word_table_snapshots(word, blocks)
    else:
        raise ValueError(f'Неподдерживаемый формат документа: {path}')
    if not chunks:
        raise ValueError(f'Документ без извлекаемого текста: {path}')
    forms = tuple(Form(form['title'], tuple(form['aliases']), form['page'], form['level'])
                  for form in info['forms'])
    return Document(document_id, info['title'], tuple(info['aliases']), info['download_url'], chunks, forms, tables)


def load_documents(directory: str | Path) -> list[Document]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f'Папка документов не найдена: {root}')
    metadata = read_metadata(root)
    documents = []
    paths = sorted(root.rglob('*'))
    validate_unique_document_paths(root, (path for path in paths if path.is_file()))
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in {'.pdf', '.docx'} or path.name.startswith('~$'):
            continue
        document_id = path.relative_to(root).as_posix()
        info = metadata.get(document_id, {})
        validate_metadata(path, document_id, info)
        try:
            documents.append(load_document(path, root, info))
        except Exception:
            logger.error('Не удалось прочитать документ')
    return documents
