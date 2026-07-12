.PHONY: install lint format typecheck test coverage demo report serve docker clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt
	$(PYTHON) -m pip install -e .

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check . --fix

typecheck:
	mypy

test:
	pytest

coverage:
	pytest --cov --cov-report=term-missing

demo:
	llmscope demo --db llmscope.db

report:
	llmscope report --db llmscope.db

serve:
	llmscope serve --db llmscope.db

docker:
	docker build -t llmscope:local .

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} +
