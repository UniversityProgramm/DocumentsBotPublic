"""Bounded service logs: no user text, paths, credentials or exception payloads."""

import logging
import time

_EVENTS = frozenset({'startup', 'search_ready', 'import', 'warmup', 'timeout',
                     'shutdown', 'queue_full', 'check', 'import_confirmation', 'request', 'update', 'operation'})
_COUNT_FIELDS = ('imported', 'updated', 'unchanged', 'deleted', 'failed')
_RESULTS = frozenset({'started', 'ok', 'failed', 'cancelled', 'fallback', 'unhandled'})
_AIOGRAM_UPDATE = 'Update id=%s is %s. Duration %d ms by bot id=%d'


class ServiceFormatter(logging.Formatter):
    def format(self, record):
        name = getattr(record, 'service_event', 'operation')
        result = getattr(record, 'service_result', 'failed' if record.levelno >= logging.WARNING else 'ok')
        duration = getattr(record, 'duration_ms', None)
        if (record.name == 'aiogram.event' and record.msg == _AIOGRAM_UPDATE
                and isinstance(record.args, tuple) and len(record.args) == 4
                and record.args[1] in ('handled', 'not handled')
                and type(record.args[2]) in (int, float)):
            name = 'update'
            result = 'ok' if record.args[1] == 'handled' else 'unhandled'
            duration = record.args[2]
        if name not in _EVENTS:
            name = 'operation'
        if result not in _RESULTS:
            result = 'failed'
        duration_text = f'{duration:.0f}' if isinstance(duration, (int, float)) and 0 <= duration < 1e12 else '-'
        component = record.name if record.name.startswith('documents_bot') else 'external'
        counts = getattr(record, 'service_counts', None)
        counts_text = ''
        if name == 'import' and isinstance(counts, dict):
            counts_text = ''.join(f' {key}={counts[key]}' for key in _COUNT_FIELDS
                                  if type(counts.get(key)) is int and 0 <= counts[key] < 10**12)
        return (f'{self.formatTime(record, "%Y-%m-%d %H:%M:%S")} '
                f'{record.levelname} component={component} event={name} '
                f'result={result} duration_ms={duration_text}{counts_text}')


def configure_logging(settings):
    level = str(settings.get('LOG_LEVEL', 'INFO')).upper()
    if level not in ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'):
        raise ValueError('LOG_LEVEL должен быть DEBUG, INFO, WARNING, ERROR или CRITICAL')
    handler = logging.StreamHandler()
    handler.setFormatter(ServiceFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)


def event(logger, name, result, duration_ms=None, *, counts=None):
    """Record only predefined service fields."""
    level = logging.WARNING if result in {'failed', 'fallback'} else logging.INFO
    logger.log(level, '', extra={'service_event': name, 'service_result': result, 'duration_ms': duration_ms, 'service_counts': counts})


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1000


def import_counts(report):
    return {key: len(getattr(report, key)) for key in _COUNT_FIELDS}
