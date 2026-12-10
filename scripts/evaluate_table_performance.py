"""Measure synthetic DOCX extraction, in-memory indexing and warm retrieval."""
import json
try:
    import resource
except ImportError:  # Windows
    resource = None
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

from docx import Document as Word
from docx.oxml import OxmlElement
from documents_bot.core.importer import load_document
from documents_bot.core.search import SearchService

def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        document = Word()
        table = document.add_table(rows=1, cols=3)
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for cell, value in zip(table.rows[0].cells, ('Прибор', 'Срок, дней', 'Стоимость, рублей')):
            cell.text = value
        for number in range(300):
            for cell, value in zip(table.add_row().cells, (f'Прибор {number}', str(number + 1), str(number * 10))):
                cell.text = value
        path = root / 'bench.docx'
        document.save(path)
        started = perf_counter()
        doc = load_document(path, root, {})
        extraction = perf_counter() - started
        started = perf_counter()
        service = SearchService([doc])
        indexing = perf_counter() - started
        service.retrieve('Какой срок прибора 125?')
        timings = []
        for number in range(30):
            started = perf_counter()
            service.retrieve(f'Какой срок прибора {number * 7}?')
            timings.append(perf_counter() - started)
        print(json.dumps({'rows': 300, 'chunks': len(doc.chunks), 'extraction_seconds': extraction,
                          'index_seconds': indexing, 'retrieval_median_seconds': statistics.median(timings),
                          'retrieval_max_seconds': max(timings), 'max_rss_platform_units': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource is not None else None}, ensure_ascii=False))


if __name__ == '__main__':
    main()
