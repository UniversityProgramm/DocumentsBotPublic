ifeq ($(OS),Windows_NT)
SHELL := cmd.exe
PYTHON ?= python
VENV_PYTHON = $(VENV)/Scripts/python.exe
else
PYTHON ?= python3
VENV_PYTHON = $(VENV)/bin/python
endif
VENV ?= .venv
RAG_MODEL ?= .models/Qwen3.5-9B-Q8_0.gguf

.DEFAULT_GOAL := help
.PHONY: help setup env venv install install-ml run run-basic run-rag index test check-venv

ifeq ($(OS),Windows_NT)
help:
	@echo make setup - create .env and install dependencies
	@echo make env - create .env from template
	@echo make install - install dependencies
	@echo make install-ml - install ML dependencies
	@echo make run - start bot using .env
	@echo make run-basic - start search without models
	@echo make run-rag - start bot with local GGUF model
	@echo make index - update document index
	@echo make test - run tests

setup: env install

env:
	@if exist .env (echo .env already exists.) else (copy /Y .env.example .env >nul && echo Created .env. Set TELEGRAM_BOT_TOKEN.)

venv:
	@if not exist "$(VENV_PYTHON)" "$(PYTHON)" -m venv "$(VENV)"

install: venv
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

install-ml: venv
	"$(VENV_PYTHON)" -m pip install -r dependencies/ml.txt

check-venv:
	@if not exist "$(VENV_PYTHON)" (echo Virtual environment not found. Run make setup. & exit /b 1)

run: check-venv
	"$(VENV_PYTHON)" -m documents_bot

run-basic: check-venv
	"$(VENV_PYTHON)" -c "import os, runpy; os.environ['GLINER_ENABLED'] = '0'; os.environ['RAG_MODEL_PATH'] = ''; runpy.run_module('documents_bot', run_name='__main__')"

run-rag: check-venv
	@if not exist "$(RAG_MODEL)" (echo Model file not found: $(RAG_MODEL) & exit /b 1)
	@set "RAG_MODEL_PATH=$(RAG_MODEL)" && "$(VENV_PYTHON)" -c "import os,sys; sys.exit(0 if os.path.isfile(os.environ['RAG_MODEL_PATH']) else 1)" || (echo Model file not found: $(RAG_MODEL) & exit /b 1)
	@set "RAG_MODEL_PATH=$(RAG_MODEL)" && "$(VENV_PYTHON)" -m documents_bot

index: check-venv
	"$(VENV_PYTHON)" -m documents_bot.import_documents

test: check-venv
	"$(VENV_PYTHON)" -m pytest
else
help:
	@printf '%s\n' \
		'make setup       Создать .env и установить основные зависимости' \
		'make env         Создать .env из .env.example' \
		'make install     Установить основные зависимости в виртуальное окружение' \
		'make install-ml  Установить зависимости для GLiNER и локальной генерации' \
		'make run         Запустить бота с настройками из .env' \
		'make run-basic   Запустить бота в режиме полнотекстового поиска' \
		'make run-rag     Запустить бота с локальной моделью GGUF' \
		'make index       Синхронизировать индекс с папкой документов' \
		'make test        Запустить pytest'

setup: env install

env:
	@if [ -e .env ] || [ -L .env ]; then \
		printf '%s\n' 'Файл .env уже существует.'; \
	else \
		(umask 077; set -C; cat < .env.example > .env) && \
		printf '%s\n' 'Создан .env. Укажите TELEGRAM_BOT_TOKEN для запуска бота.'; \
	fi

venv:
	@if [ ! -x "$(VENV_PYTHON)" ]; then \
		"$(PYTHON)" -m venv "$(VENV)"; \
	fi

install: venv
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

install-ml: venv
	"$(VENV_PYTHON)" -m pip install -r dependencies/ml.txt

check-venv:
	@test -x "$(VENV_PYTHON)" || { \
		printf '%s\n' 'Виртуальное окружение не найдено. Выполните make setup.' >&2; \
		exit 1; \
	}

run: check-venv
	"$(VENV_PYTHON)" -m documents_bot

run-basic: check-venv
	GLINER_ENABLED=0 RAG_MODEL_PATH= "$(VENV_PYTHON)" -m documents_bot

run-rag: check-venv
	@test -f "$(RAG_MODEL)" || { \
		printf 'Файл модели не найден: %s\n' "$(RAG_MODEL)" >&2; \
		exit 1; \
	}
	RAG_MODEL_PATH="$(RAG_MODEL)" "$(VENV_PYTHON)" -m documents_bot

index: check-venv
	"$(VENV_PYTHON)" -m documents_bot.import_documents

test: check-venv
	"$(VENV_PYTHON)" -m pytest

endif
