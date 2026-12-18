"""Valida a classificação de tom do LLM sem rotulagem manual.

1. Reação do mercado: compara o tom com a revisão da mediana Focus para a reunião seguinte,
   na semana após o comunicado (rótulo objetivo, mas ruidoso).
2. Concordância entre dois modelos de famílias diferentes.
3. Estabilidade: mesma configuração rodada duas vezes numa amostra.
4. Custos: tokens e latência registrados em cada chamada.

Saídas: data/processed/validacao_llm.json e data/processed/divergencias_llm.csv

Uso: python -m copom.validate_llm
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from copom.config import INTERIM, PROCESSED
from copom.features import llm_table, load_features, models_in_use

ORDER = ["brando", "neutro", "duro"]
DIC_TOL = 0.15


def dic_to_tone(x: float) -> str:
    return "duro" if x > DIC_TOL else ("brando" if x < -DIC_TOL else "neutro")


def kappa(a, b) -> float:
    """Kappa de Cohen com peso linear (as classes são ordenadas)."""
    if len(a) < 5:
        return float("nan")
    return float(cohen_kappa_score(a, b, labels=ORDER, weights="linear"))


def market_agreement(df: pd.DataFrame, tone_col: str, score_col: str) -> dict:
    sub = df.dropna(subset=["rotulo_mercado", tone_col, score_col])
    if len(sub) < 5:
        return {"n": len(sub)}
    rho, p = spearmanr(sub[score_col], sub.focus_revisao)
    return {
        "n": int(len(sub)),
        "kappa_ponderado": round(kappa(sub[tone_col], sub.rotulo_mercado), 3),
        "concordancia": round(float((sub[tone_col] == sub.rotulo_mercado).mean()), 3),
        "spearman_revisao_focus": round(float(rho), 3),
        "spearman_p": round(float(p), 4),
    }


def main() -> dict:
    model, alt = models_in_use()
    df = load_features()
    df = df[df.alvo.notna()].copy()
    df["dic_tom"] = df.dic_score.map(dic_to_tone)

    prim = llm_table("principal").rename(
        columns={"tom": "tom_p", "score": "score_p", "modelo": "modelo_p"}
    )
    sec = llm_table("alternativo").rename(columns={"tom": "tom_a", "score": "score_a"})
    rep = llm_table("principal", rodada=1).rename(
        columns={"tom": "tom_r", "score": "score_r", "modelo": "modelo_r"}
    )
    base = df.merge(
        prim[["reuniao", "tom_p", "score_p", "justificativa"]], on="reuniao", how="left"
    )
    base = base.merge(sec[["reuniao", "tom_a", "score_a"]], on="reuniao", how="left")

    out: dict = {"modelo_principal": model, "modelo_alternativo": alt, "n_reunioes": int(len(df))}
    out["cobertura"] = {
        "principal": int(base.tom_p.notna().sum()),
        "alternativo": int(base.tom_a.notna().sum()),
        "principal_rodada_2": int(len(rep)),
        # Quantas classificações do papel principal vieram de cada modelo (fallback)
        "principal_por_modelo": prim.modelo_p.value_counts().to_dict(),
    }
    out["distribuicao_rotulo_mercado"] = df.rotulo_mercado.value_counts().to_dict()
    out["mercado"] = {
        "principal": market_agreement(base, "tom_p", "score_p"),
        "alternativo": market_agreement(base, "tom_a", "score_a"),
        "dicionario": market_agreement(base, "dic_tom", "dic_score"),
    }
    late = base[base.data >= "2017-01-01"]
    out["mercado_2017"] = {
        "principal": market_agreement(late, "tom_p", "score_p"),
        "alternativo": market_agreement(late, "tom_a", "score_a"),
        "dicionario": market_agreement(late, "dic_tom", "dic_score"),
    }

    both = base.dropna(subset=["tom_p", "tom_a"])
    out["entre_modelos"] = {
        "n": int(len(both)),
        "kappa_ponderado": round(kappa(both.tom_p, both.tom_a), 3) if len(both) else None,
        "concordancia": round(float((both.tom_p == both.tom_a).mean()), 3) if len(both) else None,
        "spearman_scores": round(float(spearmanr(both.score_p, both.score_a)[0]), 3)
        if len(both) > 2
        else None,
    }

    stab = prim.merge(rep[["reuniao", "tom_r", "score_r", "modelo_r"]], on="reuniao")
    stab = stab[stab.modelo_p == stab.modelo_r]  # só compara o mesmo modelo
    out["estabilidade"] = {
        "n": int(len(stab)),
        "concordancia": round(float((stab.tom_p == stab.tom_r).mean()), 3) if len(stab) else None,
        "kappa_ponderado": round(kappa(stab.tom_p, stab.tom_r), 3) if len(stab) else None,
        "score_identico": round(float((stab.score_p == stab.score_r).mean()), 3)
        if len(stab)
        else None,
    }

    usage_path = INTERIM / "llm_usage.csv"
    if usage_path.exists():
        u = pd.read_csv(usage_path)
        g = u.groupby("modelo").agg(
            chamadas=("reuniao", "size"),
            tokens_entrada=("prompt_tokens", "sum"),
            tokens_saida=("completion_tokens", "sum"),
            latencia_total_s=("latencia_s", "sum"),
            latencia_media_s=("latencia_s", "mean"),
        )
        out["custos"] = json.loads(g.round(2).to_json(orient="index"))

    # Maiores divergências com o mercado, para inspeção qualitativa
    div = base.dropna(subset=["score_p", "focus_revisao"]).copy()
    div["divergencia"] = (
        -np.sign(div.score_p)
        * np.sign(div.focus_revisao)
        * (div.score_p.abs() + div.focus_revisao.abs() * 4)
    )
    cols = [
        "reuniao",
        "data",
        "decisao",
        "alvo",
        "tom_p",
        "score_p",
        "focus_revisao",
        "rotulo_mercado",
        "justificativa",
    ]
    div[div.divergencia > 0].sort_values("divergencia", ascending=False)[cols].head(5).to_csv(
        PROCESSED / "divergencias_llm.csv", index=False, date_format="%Y-%m-%d"
    )

    (PROCESSED / "validacao_llm.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    main()
