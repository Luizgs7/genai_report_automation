"""Coleta os comunicados do Copom na API do site do Banco Central.

Guarda as respostas brutas da API num único arquivo, data/raw/copom_comunicados.json
(lista ordenada por reunião), e gera a tabela de texto limpo em data/interim/comunicados.csv.
Reuniões já presentes no arquivo não são buscadas de novo.

Uso:
  python -m copom.collect_copom               # baixa o que falta e gera a tabela
  python -m copom.collect_copom --no-download # só gera a tabela a partir do JSON bruto
"""

from __future__ import annotations

import argparse
import json
import re

import pandas as pd
from bs4 import BeautifulSoup

from copom import http
from copom.config import BCB_COPOM, INTERIM, RAW

RAW_FILE = RAW / "copom_comunicados.json"


def load_raw() -> dict[int, dict]:
    if not RAW_FILE.exists():
        return {}
    return {int(d["nro_reuniao"]): d for d in json.loads(RAW_FILE.read_text())}


def save_raw(raw: dict[int, dict]) -> None:
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = [raw[k] for k in sorted(raw)]
    RAW_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def html_to_text(html: str) -> str:
    """Remove tags HTML e normaliza espaços (inclui o zero-width space do site)."""
    text = BeautifulSoup(html or "", "html.parser").get_text(" ")
    text = text.replace("\u200b", " ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def list_meetings() -> list[dict]:
    resp = http.get(f"{BCB_COPOM}/comunicados", params={"quantidade": 2000})
    return resp.json()["conteudo"]


def fetch_detail(nro: int) -> dict:
    resp = http.get(f"{BCB_COPOM}/comunicados_detalhes", params={"nro_reuniao": nro})
    conteudo = resp.json()["conteudo"]
    if not conteudo:
        raise RuntimeError(f"Comunicado da reunião {nro} veio vazio")
    return conteudo[0]


def collect() -> pd.DataFrame:
    meetings = list_meetings()
    raw = load_raw()
    novos = 0
    for m in meetings:
        nro = int(m["nro_reuniao"])
        if nro in raw:
            continue
        raw[nro] = fetch_detail(nro)
        novos += 1
        if novos % 20 == 0:  # salva o progresso em coletas longas
            save_raw(raw)
    save_raw(raw)
    print(f"Comunicados: {len(meetings)} listados, {novos} novos baixados")
    return build_table()


def build_table() -> pd.DataFrame:
    rows = []
    for d in load_raw().values():
        rows.append(
            {
                "reuniao": int(d["nro_reuniao"]),
                "data": d["dataReferencia"][:10],
                "titulo": d.get("titulo", ""),
                "texto": html_to_text(d.get("textoComunicado", "")),
            }
        )
    df = pd.DataFrame(rows).sort_values("reuniao").reset_index(drop=True)
    df["n_palavras"] = df["texto"].str.split().str.len()
    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_csv(INTERIM / "comunicados.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    if ap.parse_args().no_download:
        print(f"Comunicados: {len(build_table())} lidos de {RAW_FILE.name}")
    else:
        collect()
