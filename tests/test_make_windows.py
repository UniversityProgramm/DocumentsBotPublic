import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(os.name != 'nt' or not shutil.which('make'), reason='Windows GNU Make required')
MAKEFILE = Path(__file__).resolve().parents[1] / 'Makefile'
VENV = Path(sys.executable).resolve().parent.parent.as_posix()


@pytest.mark.parametrize('target', ['run', 'run-basic', 'run-rag'])
def test_make_windows_runs_bot_with_expected_environment(tmp_path, target):
    package = tmp_path / 'documents_bot'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / '__main__.py').write_text(
        'import json, os\nprint("BOT_TEST:" + json.dumps({k: os.environ.get(k) for k in '
        '("GLINER_ENABLED", "RAG_MODEL_PATH")}))\n', encoding='utf-8')
    model = tmp_path / 'model file.gguf'
    model.touch()
    env = os.environ.copy()
    env.pop('RAG_MODEL_PATH', None)
    env.pop('GLINER_ENABLED', None)
    command = ['make', '-f', str(MAKEFILE), target, f'VENV={VENV}', f'RAG_MODEL={model.as_posix()}']
    result = subprocess.run(command, cwd=tmp_path, env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    values = json.loads(next(line.removeprefix('BOT_TEST:') for line in result.stdout.splitlines()
                             if line.startswith('BOT_TEST:')))
    if target == 'run':
        assert values == {'GLINER_ENABLED': None, 'RAG_MODEL_PATH': None}
    elif target == 'run-basic':
        assert values == {'GLINER_ENABLED': '0', 'RAG_MODEL_PATH': ''}
    else:
        assert values['RAG_MODEL_PATH'] == model.as_posix()


def test_make_windows_missing_venv_is_reported(tmp_path):
    result = subprocess.run(['make', '-f', str(MAKEFILE), 'check-venv', 'VENV=missing'], cwd=tmp_path,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode != 0
    assert 'Virtual environment not found' in result.stdout


def test_make_windows_reports_missing_model(tmp_path):
    model = (tmp_path / 'missing.gguf').as_posix()
    result = subprocess.run(['make', '-f', str(MAKEFILE), 'run-rag', f'VENV={VENV}',
                             f'RAG_MODEL={model}'], cwd=tmp_path, text=True, capture_output=True, timeout=30)
    assert result.returncode != 0
    assert 'Model file not found' in result.stdout


def test_make_windows_rejects_directory_as_model(tmp_path):
    package = tmp_path / 'documents_bot'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / '__main__.py').write_text('print("BOT_TEST:started")', encoding='utf-8')
    model = tmp_path / 'model directory.gguf'
    model.mkdir()
    result = subprocess.run(['make', '-f', str(MAKEFILE), 'run-rag', f'VENV={VENV}',
                             f'RAG_MODEL={model.as_posix()}'], cwd=tmp_path,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode != 0
    assert 'Model file not found' in result.stdout
    assert 'BOT_TEST:started' not in result.stdout


def test_make_windows_env_does_not_replace_existing_file(tmp_path):
    target = tmp_path / '.env'
    target.write_text('existing-settings\n', encoding='utf-8')
    (tmp_path / '.env.example').write_text('template\n', encoding='utf-8')
    result = subprocess.run(['make', '-f', str(MAKEFILE), 'env'], cwd=tmp_path,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0
    assert target.read_text(encoding='utf-8') == 'existing-settings\n'
