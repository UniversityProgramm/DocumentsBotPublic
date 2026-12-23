from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    document_id: str
    text: str
    page: int | None = None
    table_headers: tuple[str, ...] = ()
    table_cells: tuple[str, ...] = ()
    table_index: int | None = None
    table_row: int | None = None
    index_rowid: int | None = None
    # Present only when the explicit header rows and this row have a
    # trustworthy one-to-one mapping to the same unmerged Word table grid.
    table_header_cells: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Form:
    title: str
    aliases: tuple[str, ...]
    page: int
    level: str


@dataclass(frozen=True)
class TableSnapshot:
    table_index: int
    rows: tuple[tuple[str, ...], ...]
    header_rows: int
    outside_text: tuple[str, ...]
    # True only for the narrow structure understood by the importer. This
    # does not establish that a number answers a question or that conditions
    # outside the document do not exist.
    complete: bool


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    aliases: tuple[str, ...]
    download_url: str | None
    chunks: tuple[Chunk, ...]
    forms: tuple[Form, ...] = ()
    table_snapshots: tuple[TableSnapshot, ...] | None = None


@dataclass(frozen=True)
class SearchResult:
    id: str
    title: str
    excerpt: str
    page: int | None
    download_url: str | None
    fragment: str | None = None
    form_title: str | None = None
    continuation: Chunk | None = None
    table_headers: tuple[str, ...] = ()
    table_cells: tuple[str, ...] = ()
    index_rowid: int | None = None
    table_header_cells: tuple[tuple[str, ...], ...] = ()
    table_snapshot: TableSnapshot | None = None
    # None denotes a manually constructed result with unknown scope; an empty
    # tuple is a document for which no education level was declared.
    education_scope: tuple[str, ...] | None = None
    table_index: int | None = None
    # Full text of the physical PDF page in source order for answer grounding.
    page_context: str | None = None
