"""Caminhos, constantes e parâmetros compartilhados pelo pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
PREDICTIONS = DATA / "predictions"
FIGURES = ROOT / "reports" / "figures"

# APIs públicas
BCB_COPOM = "https://www.bcb.gov.br/api/servico/sitebcb/copom"
BCB_SGS = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
BCB_OLINDA = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata"
BRASILAPI = "https://brasilapi.com.br/api"

# Séries do SGS usadas no projeto
SGS_SERIES = {
    "selic_meta": 432,  # Meta Selic definida pelo Copom (% a.a., diária)
    "ipca_12m": 13522,  # IPCA acumulado em 12 meses (% , mensal)
    "meta_inflacao": 13521,  # Meta de inflação (% , anual)
    "ptax_venda": 1,  # Dólar comercial, venda (R$/US$, diária)
}

# Classes do alvo
DECISIONS = ["cortar", "manter", "subir"]
# Variações da meta menores que isto (p.p.) contam como "manter"
DECISION_TOL = 0.01
# Limiar de variação da mediana Focus (p.p.) para rótulo de mercado
FOCUS_TOL = 0.05

# Primeira reunião da amostra de modelagem (Focus por reunião começa a cobrir 2006)
MODEL_START = "2006-01-01"
# Reuniões iniciais usadas só para treino na validação temporal
MIN_TRAIN = 48

HTTP_TIMEOUT = 60
USER_AGENT = "copom-tom-research/0.1 (projeto pessoal de analise de dados)"
