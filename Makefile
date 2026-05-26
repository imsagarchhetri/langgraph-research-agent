# Developer shortcuts. These commands are intentionally small wrappers around
# standard Python tooling so the project remains easy to understand in an
# interview, code review, or production onboarding session.

.PHONY: install test lint typecheck run ui eval docker

install:
	python3.11 -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip
	. .venv/bin/activate && pip install -r requirements.txt -r requirements-dev.txt

test:
	pytest

lint:
	ruff check .

typecheck:
	mypy app eval tests

run:
	python -m app.research_agent.cli "What are the production trade-offs of agentic RAG?"

ui:
	streamlit run ui/streamlit_app.py

eval:
	python -m eval.run_eval --dataset eval/golden.jsonl --mock

docker:
	docker compose up --build
