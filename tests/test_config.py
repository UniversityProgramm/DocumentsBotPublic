import os
import subprocess
import sys

from documents_bot.config import load_settings


def test_dotenv_settings_are_loaded_without_mutating_the_environment(tmp_path, monkeypatch):
    env_file = tmp_path / '.env'
    env_file.write_text('TELEGRAM_BOT_TOKEN=from-file\nGLINER_ENABLED=0\nRAG_MODEL_PATH=\n', encoding='utf-8')
    monkeypatch.delenv('TELEGRAM_BOT_TOKEN', raising=False)
    monkeypatch.delenv('GLINER_ENABLED', raising=False)
    monkeypatch.delenv('RAG_MODEL_PATH', raising=False)
    result = load_settings(env_file)
    assert result['TELEGRAM_BOT_TOKEN'] == 'from-file'
    assert result['GLINER_ENABLED'] == '0'
    assert result['RAG_MODEL_PATH'] == ''
    assert 'TELEGRAM_BOT_TOKEN' not in os.environ


def test_environment_overrides_dotenv_including_empty_values(tmp_path, monkeypatch):
    env_file = tmp_path / '.env'
    env_file.write_text('TELEGRAM_BOT_TOKEN=file-token\nRAG_MODEL_PATH=model.gguf\n', encoding='utf-8')
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'env-token')
    monkeypatch.setenv('RAG_MODEL_PATH', '')
    result = load_settings(env_file)
    assert result['TELEGRAM_BOT_TOKEN'] == 'env-token'
    assert result['RAG_MODEL_PATH'] == ''


def test_absent_dotenv_falls_back_to_environment(tmp_path, monkeypatch):
    monkeypatch.setenv('GLINER_ENABLED', '0')
    assert load_settings(tmp_path / 'missing.env')['GLINER_ENABLED'] == '0'


def test_import_command_reads_dotenv_from_current_project(tmp_path):
    docs = tmp_path / 'custom-documents'
    docs.mkdir()
    db = tmp_path / 'custom-index.sqlite3'
    (tmp_path / '.env').write_text(f'DOCUMENTS_PATH={docs}\nINDEX_PATH={db}\n', encoding='utf-8')
    root = os.fspath(__import__('pathlib').Path(__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if k not in ('DOCUMENTS_PATH', 'INDEX_PATH')}
    env['PYTHONPATH'] = root
    process = subprocess.run([sys.executable, '-m', 'documents_bot.import_documents'], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert db.is_file()


def test_missing_token_explains_dotenv_configuration(tmp_path):
    root = os.fspath(__import__('pathlib').Path(__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if k != 'TELEGRAM_BOT_TOKEN'}
    env['PYTHONPATH'] = root
    process = subprocess.run([sys.executable, '-m', 'documents_bot'], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert process.returncode != 0
    assert 'TELEGRAM_BOT_TOKEN' in process.stderr
    assert '.env' in process.stderr
