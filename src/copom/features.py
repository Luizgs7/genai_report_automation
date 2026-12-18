"""Junta o dataset por reunião, as features de texto e o tom do LLM numa só tabela."""

from __future__ import annotations

import os

import pandas as pd
from dotenv import load_dotenv

from copom.config import INTERIM, MODEL_START, PROCESSED, ROOT

MACRO = [
    "selic_depois",
    "variacao",
    "ipca_gap",
    "focus_ipca_gap",
    "focus_implicito_pos",
    "ptax_var_90d",
    "juro_real_ex_post",
]
DICT = ["dic_score", "sim_anterior"]
LLM = ["llm_score"]


def models_in_use() -> tuple[str, str]:
    load_dotenv(ROOT / ".env")
    return (
        os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        os.getenv("GROQ_MODEL_ALT", "qwen/qwen3.8-27b"),
    )


def llm_table(papel: str = "principal", rodada: int = 0) -> pd.DataFrame:
    """Classificações de um papel (principal / alternativo), com o modelo efetivamente usado."""
    from copom.llm_tone import with_roles

    cols = ["reuniao", "modelo", "tom", "score", "proximo_passo", "justificativa"]
    path = INTERIM / "llm_tone.jsonl"
    if not path.exists():
        return pd.DataFrame(columns=cols)
    llm = with_roles(pd.read_json(path, lines=True))
    llm = llm[(llm.papel == papel) & (llm.rodada == rodada)]
    return llm.drop_duplicates("reuniao", keep="last")[cols]


def load_features(all_rows: bool = False) -> pd.DataFrame:
    """Tabela de modelagem. Por padrão, só reuniões a partir de MODEL_START com Focus."""
    df = pd.read_csv(PROCESSED / "reunioes.csv", parse_dates=["data", "data_seguinte"])
    txt = pd.read_csv(INTERIM / "text_features.csv")
    com = pd.read_csv(INTERIM / "comunicados.csv")[["reuniao", "texto"]]
    llm = llm_table("principal").rename(
        columns={
            "modelo": "llm_modelo",
            "tom": "llm_tom",
            "score": "llm_score",
            "proximo_passo": "llm_proximo_passo",
            "justificativa": "llm_justificativa",
        }
    )
    df = df.merge(txt, on="reuniao", how="left").merge(com, on="reuniao", how="left")
    df = df.merge(llm, on="reuniao", how="left")
    df["llm_disponivel"] = df.llm_score.notna()
    # Sem classificação ainda: tom neutro (0). A cobertura é reportada no relatório.
    df["llm_score"] = df.llm_score.fillna(0.0)
    if not all_rows:
        # A última reunião fica de fora aqui (alvo desconhecido) só se não houver Focus;
        # o filtro de alvo é aplicado no treino/avaliação.
        df = df[(df.data >= MODEL_START)].reset_index(drop=True)
    return df
