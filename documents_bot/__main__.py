import argparse
import asyncio
import logging
from time import perf_counter

from .config import load_settings
from .startup import check_settings
from .logging_setup import configure_logging, event, elapsed_ms
from .application import (_admin_ids, _rag_int, _load_extractor, run_application,
                          RAGAnswerer, PersistentStore, SearchService, create_dispatcher)


async def main():
    return await run_application(load_settings(), answerer_factory=RAGAnswerer,
                                 store_factory=PersistentStore, search_factory=SearchService,
                                 dispatcher_factory=create_dispatcher, extractor_loader=_load_extractor)


def cli():
    parser = argparse.ArgumentParser(description='DocumentsBot')
    parser.add_argument('--check', action='store_true', help='проверить настройки и FTS5 без сети')
    args = parser.parse_args()
    settings = load_settings()
    try:
        configure_logging(settings)
        if args.check:
            started = perf_counter()
            check_settings(settings)
            event(logging.getLogger(__name__), 'check', 'ok', elapsed_ms(started))
            print('Настройки и FTS5 проверены.')
            return
        asyncio.run(main())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    cli()
