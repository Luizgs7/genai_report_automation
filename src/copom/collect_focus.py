"""Coleta as expectativas do Boletim Focus (API Olinda do Banco Central).

- ExpectativasMercadoSelic: mediana da Selic esperada para cada reunião (código R{k}/{ano}).
- ExpectativasMercadoInflacao12Meses: IPCA esperado para os próximos 12 meses (suavizado).

Usa apenas baseCalculo = 0 (todos os respondentes). Saída em data/raw/focus/.

Uso: python -m copom.collect_focus
"""

from __future__ import annotations

import io
from urllib.parse import quote, urlencode

import pandas as pd

from copom import http
from copom.config import BCB_OLINDA, RAW

RAW_DIR = RAW / "focus"


def _fetch_csv(resource: str, flt: str, select: str) -> pd.DataFrame:
    # A Olinda não aceita "+" como espaço: a query é montada com %20
    query = urlencode(
        {"$format": "text/csv", "$filter": flt, "$select": select}, quote_via=quote, safe="$,'/"
    )
    resp = http.get(f"{BCB_OLINDA}/{resource}?{query}")
    # A Olinda usa vírgula decimal no CSV
    return pd.read_csv(io.StringIO(resp.text), decimal=",")


def collect() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    selic = _fetch_csv("ExpectativasMercadoSelic", "baseCalculo eq 0", "Data,Reuniao,Mediana")
    selic = selic.sort_values(["Data", "Reuniao"]).reset_index(drop=True)
    selic.to_csv(RAW_DIR / "selic_por_reuniao.csv", index=False)
    print(f"Focus Selic: {len(selic)} linhas, {selic.Data.min()} a {selic.Data.max()}")

    ipca = _fetch_csv(
        "ExpectativasMercadoInflacao12Meses",
        "Indicador eq 'IPCA' and Suavizada eq 'S' and baseCalculo eq 0",
        "Data,Mediana",
    )
    ipca = ipca.sort_values("Data").reset_index(drop=True)
    ipca.to_csv(RAW_DIR / "ipca_12m.csv", index=False)
    print(f"Focus IPCA 12m: {len(ipca)} linhas, {ipca.Data.min()} a {ipca.Data.max()}")


if __name__ == "__main__":
    collect()
