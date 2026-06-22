# Hindsight — common workflows. Everything here runs offline with zero API cost.
.PHONY: help install dev-install demo corpus eval dashboard test lint clean

help:
	@echo "Hindsight targets:"
	@echo "  make install      Install the package (core, CPU-only)"
	@echo "  make dev-install  Install with dev extras (pytest, ruff)"
	@echo "  make demo         Record + replay + attribute one seeded-bug run"
	@echo "  make corpus       Generate the labeled seeded-bug corpus"
	@echo "  make eval         Evaluate all attributors on the corpus -> results table"
	@echo "  make dashboard    Build the self-contained HTML debugging dashboard"
	@echo "  make test         Run the test suite"
	@echo "  make lint         Run ruff"
	@echo "  make clean        Remove generated artifacts"

install:
	pip install -e .

dev-install:
	pip install -e ".[dev]"

demo:
	hindsight demo --out data/runs

corpus:
	hindsight corpus --n 300 --out data/corpus/corpus.jsonl

eval: corpus
	hindsight eval --corpus data/corpus/corpus.jsonl --out data/results

dashboard:
	hindsight dashboard --corpus data/corpus/corpus.jsonl --out dashboard_out/index.html

test:
	pytest

lint:
	ruff check src tests

clean:
	rm -rf data/corpus data/runs data/results dashboard_out
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
