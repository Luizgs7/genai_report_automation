"""Snapshot das taxas atuais na BrasilAPI (/api/taxas/v1).

Usado para conferir, de forma independente, a meta Selic mais recente obtida no SGS.
Cada execução acrescenta uma linha por taxa em data/raw/brasilapi/taxas.csv.

Uso: python -m copom.collect_brasilapi
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from copom import http
from copom.config import BRASILAPI, RAW

RAW_DIR = RAW / "brasilapi"


def collect() -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data = http.get(f"{BRASILAPI}/taxas/v1").json()
    snap = pd.DataFrame(data).rename(columns={"nome": "taxa"})
    snap.insert(0, "data_coleta", date.today().isoformat())
    path = RAW_DIR / "taxas.csv"
    if path.exists():
        old = pd.read_csv(path)
        snap = pd.concat([old[old.data_coleta != snap.data_coleta.iloc[0]], snap])
    snap.to_csv(path, index=False)
    print(f"BrasilAPI taxas: {data}")
    return snap


if __name__ == "__main__":
    collect()
