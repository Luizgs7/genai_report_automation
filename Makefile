# Pipeline completo: make all  |  Só com os dados versionados (sem rede): make offline
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
QUARTO ?= $(if $(wildcard .venv/bin/quarto),.venv/bin/quarto,quarto)
export PYTHONPATH := src
export QUARTO_PYTHON := $(abspath $(PYTHON))
STABILITY ?= 30
PREDICT_FLAGS ?=

.PHONY: all offline collect dataset llm analysis report test lint clean

all: collect dataset llm analysis report

offline: dataset
	$(MAKE) analysis PREDICT_FLAGS=--no-history
	$(MAKE) report

collect:
	$(PYTHON) -m copom.collect_copom
	$(PYTHON) -m copom.collect_sgs
	$(PYTHON) -m copom.collect_focus
	$(PYTHON) -m copom.collect_brasilapi

dataset:
	$(PYTHON) -m copom.collect_copom --no-download
	$(PYTHON) -m copom.build_dataset
	$(PYTHON) -m copom.text_features

# Retomável: só chama a API para o que não está no cache; para ao atingir a cota diária
llm: dataset
	$(PYTHON) -m copom.llm_tone
	$(PYTHON) -m copom.llm_tone --alt
	$(PYTHON) -m copom.llm_tone --stability $(STABILITY)

analysis: dataset
	$(PYTHON) -m copom.model
	$(PYTHON) -m copom.validate_llm
	$(PYTHON) -m copom.predict_next $(PREDICT_FLAGS)
	$(PYTHON) -m copom.figures
	$(PYTHON) -m copom.update_readme

# Relatório completo (HTML autocontido, versionado) e painel para o GitHub Pages
report:
	$(QUARTO) render reports/relatorio_completo.qmd
	$(QUARTO) render site
	$(PYTHON) -m copom.screenshot

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

# Remove caches e saídas regeneráveis (não toca em dados brutos, cache do LLM nem histórico)
clean:
	rm -rf site/_site site/.quarto reports/.quarto .pytest_cache .ruff_cache
	rm -rf data/processed data/interim/comunicados.csv data/interim/text_features.csv
	rm -f data/predictions/proxima_reuniao.json
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
