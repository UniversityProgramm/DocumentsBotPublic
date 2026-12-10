"""Build source-bound candidates from simple textual Word tables."""

import re

from ..core.models import SearchResult


def table_text_candidate(source: SearchResult) -> str | None:
    """Keep every header and value from one complete, unambiguous table row."""
    snapshot = source.table_snapshot
    if (source.page is not None or not source.title or not source.table_cells
            or snapshot is None or not snapshot.complete or snapshot.outside_text
            or snapshot.header_rows != 1 or len(snapshot.rows) != 2
            or source.table_index != snapshot.table_index):
        return None

    headers, values = snapshot.rows
    if (len(headers) < 2 or len(headers) != len(values)
            or any(not item.strip() for item in (*headers, *values))
            or values != source.table_cells
            or source.table_header_cells != (headers,)
            or source.table_headers != (' | '.join(headers),)
            or source.excerpt != ' | '.join(values)):
        return None

    # Numeric values require the separate, question-specific table binding
    # checks, including validation of units and conflicting amounts.
    if any(re.search(r'\d', item) for item in (*headers, *values)):
        return None
    summary = '; '.join(f'{header}: {value}' for header, value in zip(headers, values))
    return summary if len(summary) <= 320 else None
