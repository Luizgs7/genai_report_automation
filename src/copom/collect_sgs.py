"""Coleta séries do SGS (Banco Central) em janelas de até 10 anos.

O SGS limita consultas de séries diárias a 10 anos, por isso a coleta é feita
em blocos. Saída: data/raw/sgs/<nome>.csv com colunas data, valor.

Uso: python -m copom.collect_sgs
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from copom import http
from copom.config import BCB_SGS, RAW, SGS_SERIES

RAW_DIR = RAW / "sgs"
START_YEAR = 1999


def fetch_series(code: int, start_year: int = START_YEAR) -> pd.DataFrame:
    frames = []
    end_year = date.today().year + 1
    for y0 in range(start_year, end_year + 1, 10):
        y1 = min(y0 + 9, end_year)
        resp = http.get(
            BCB_SGS.format(code=code),
            params={"formato": "json", "dataInicial": f"01/01/{y0}", "dataFinal": f"31/12/{y1}"},
        )
        # O SGS responde 404 ou lista vazia quando não há dados no intervalo
        data = resp.json() if resp.text.strip().startswith("[") else []
        if data:
            frames.append(pd.DataFrame(data))
    df = pd.concat(frames, ignore_index=True)
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["valor"] = pd.to_numeric(df["valor"])
    return df.drop_duplicates("data").sort_values("data").reset_index(drop=True)


def collect() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, code in SGS_SERIES.items():
        df = fetch_series(code)
        df.to_csv(RAW_DIR / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        inicio, fim = df.data.min(), df.data.max()
        print(f"SGS {code} ({name}): {len(df)} obs, {inicio:%Y-%m-%d} a {fim:%Y-%m-%d}")


if __name__ == "__main__":
    collect()
