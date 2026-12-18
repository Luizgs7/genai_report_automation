"""Funções que carregam os resultados e montam tabelas e frases do relatório Quarto.

As frases de resultado são geradas a partir dos números, para o texto não ficar
desatualizado quando o pipeline roda de novo com mais dados.
"""

from __future__ import annotations

import json

import pandas as pd

from copom.config import INTERIM, PREDICTIONS, PROCESSED, RAW
from copom.model import ML_MODELS, MODEL_LABELS, PERIODS, best_ml_model

FULL, LATE = list(PERIODS)
TEXT_MODELS = [m for m in ML_MODELS if m != "logit_macro"]


def pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f}%".replace(".", ",")


def data_br(iso: str | None) -> str:
    return "data a definir" if not iso else pd.Timestamp(iso).strftime("%d/%m/%Y")


def num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def load() -> dict:
    r = {
        "reunioes": pd.read_csv(PROCESSED / "reunioes.csv", parse_dates=["data"]),
        "metricas": pd.read_csv(PROCESSED / "metricas.csv"),
        "comparacoes": pd.read_csv(PROCESSED / "comparacoes.csv"),
        "oos": pd.read_csv(PROCESSED / "predicoes_oos.csv", parse_dates=["data"]),
        "validacao": json.loads((PROCESSED / "validacao_llm.json").read_text()),
        "divergencias": pd.read_csv(PROCESSED / "divergencias_llm.csv"),
        "proxima": json.loads((PREDICTIONS / "proxima_reuniao.json").read_text()),
        "historico": pd.read_csv(PREDICTIONS / "history.csv"),
        "comunicados": pd.read_csv(INTERIM / "comunicados.csv"),
        "taxas": pd.read_csv(RAW / "brasilapi" / "taxas.csv"),
    }
    r["melhor"] = best_ml_model(r["metricas"])
    return r


def metric(r: dict, period: str, model: str, col: str = "f1_macro") -> float:
    m = r["metricas"]
    return float(m[(m.periodo == period) & (m.modelo == model)][col].iloc[0])


def best_text_model(r: dict, period: str) -> str:
    m = r["metricas"]
    sub = m[(m.periodo == period) & m.modelo.isin(TEXT_MODELS)]
    return str(sub.sort_values(["f1_macro", "acuracia"], ascending=False).modelo.iloc[0])


def comparison(r: dict, period: str, model: str, against: str) -> dict:
    c = r["comparacoes"]
    row = c[(c.periodo == period) & (c.modelo == model) & (c.contra == against)]
    return row.iloc[0].to_dict()


def verdict(r: dict, period: str) -> str:
    """Frase com a resposta à pergunta de pesquisa num período de teste."""
    best_txt = best_text_model(r, period)
    vs_p = comparison(r, period, best_txt, "persistencia")
    vs_m = comparison(r, period, best_txt, "logit_macro")
    f_txt, f_per = metric(r, period, best_txt), metric(r, period, "persistencia")
    f_mac = metric(r, period, "logit_macro")
    signif_p = vs_p["ic_inf"] > 0
    signif_m = vs_m["ic_inf"] > 0

    def rel(a: float, b: float, alvo: str) -> str:
        if round(a, 3) == round(b, 3):
            return f"igual ao {alvo}"
        return f"{'acima' if a > b else 'abaixo'} d{'a' if alvo == 'persistência' else 'o'} {alvo}"

    nome = (
        MODEL_LABELS[best_txt]
        .replace("Logística", "logística")
        .replace("Gradient boosting", "gradient boosting")
    )
    txt = (
        f"o melhor modelo com texto ({nome}) teve F1 macro de {num(f_txt)}, "
        f"{rel(f_txt, f_per, 'persistência')} ({num(f_per)}) e "
        f"{rel(f_txt, f_mac, 'modelo só macro')} ({num(f_mac)})"
    )
    if signif_p or signif_m:
        alvo = "da persistência" if signif_p else "do modelo só macro"
        txt += f"; a vantagem sobre o desempenho {alvo} tem intervalo de 95% acima de zero."
    else:
        txt += (
            "; nenhuma diferença é estatisticamente clara (os intervalos de 95% da diferença "
            "pareada incluem zero)."
        )
    return txt


def metrics_table(r: dict) -> pd.DataFrame:
    m = r["metricas"].copy()
    m["F1 macro (IC 95%)"] = m.apply(
        lambda x: f"{num(x.f1_macro)} ({num(x.f1_ic_inf)}–{num(x.f1_ic_sup)})", axis=1
    )
    m["Acurácia"] = m.acuracia.map(pct)
    m["Acurácia bal."] = m.acuracia_balanceada.map(pct)
    t = m.pivot(index="descricao", columns="periodo", values=["F1 macro (IC 95%)", "Acurácia"])
    t = t.reindex([MODEL_LABELS[k] for k in MODEL_LABELS])
    t.columns = [f"{a} · {b.split(' (')[0]}" for a, b in t.columns]
    t.index.name = "Modelo"
    return t


def comparisons_table(r: dict, period: str) -> pd.DataFrame:
    c = r["comparacoes"]
    c = c[(c.periodo == period) & c.modelo.isin(ML_MODELS + ["llm_zero_shot", "focus_pos"])]
    out = pd.DataFrame(
        {
            "Modelo": c.modelo.map(MODEL_LABELS),
            "Contra": c.contra.map({"persistencia": "persistência", "logit_macro": "só macro"}),
            "Δ F1 macro": c.diferenca.map(lambda x: f"{x:+.3f}".replace(".", ",")),
            "IC 95%": c.apply(lambda x: f"[{num(x.ic_inf, 3)}; {num(x.ic_sup, 3)}]", axis=1),
            "P(não melhor)": c.p_nao_melhor.map(lambda x: num(x, 2)),
        }
    )
    return out.reset_index(drop=True)


def validation_table(r: dict) -> pd.DataFrame:
    v = r["validacao"]
    rows = []
    for period_key, label in [("mercado", "2006–2026"), ("mercado_2017", "2017–2026")]:
        for who, name in [
            ("principal", f"LLM principal ({v['modelo_principal']})"),
            ("alternativo", f"LLM alternativo ({v['modelo_alternativo']})"),
            ("dicionario", "Dicionário (baseline)"),
        ]:
            d = v[period_key].get(who, {})
            if d.get("n", 0) < 5:
                rows.append({"Período": label, "Classificador": name, "n": d.get("n", 0)})
                continue
            rows.append(
                {
                    "Período": label,
                    "Classificador": name,
                    "n": d["n"],
                    "Kappa ponderado": num(d["kappa_ponderado"]),
                    "Concordância": pct(d["concordancia"]),
                    "Spearman (score × revisão Focus)": num(d["spearman_revisao_focus"]),
                    "p-valor": num(d["spearman_p"], 3),
                }
            )
    return pd.DataFrame(rows).fillna("–")


def costs_table(r: dict) -> pd.DataFrame:
    custos = r["validacao"].get("custos", {})
    rows = []
    for model, c in custos.items():
        rows.append(
            {
                "Modelo": model,
                "Chamadas": int(c["chamadas"]),
                "Tokens de entrada": f"{int(c['tokens_entrada']):,}".replace(",", "."),
                "Tokens de saída": f"{int(c['tokens_saida']):,}".replace(",", "."),
                "Latência média (s)": num(c["latencia_media_s"]),
                "Tempo total de API (min)": num(c["latencia_total_s"] / 60, 1),
            }
        )
    return pd.DataFrame(rows)


def to_md(df: pd.DataFrame, index: bool = False) -> str:
    # disable_numparse: mantém a formatação brasileira já aplicada (ex.: "7.640")
    return df.to_markdown(index=index, disable_numparse=True)


def conclusion(r: dict) -> str:
    """Resposta direta à pergunta, a partir das comparações pareadas em 2017–2026."""
    c = r["comparacoes"]
    sub = c[(c.periodo == LATE) & c.modelo.isin(TEXT_MODELS)]
    wins_p = sub[(sub.contra == "persistencia") & (sub.ic_inf > 0)]
    wins_m = sub[(sub.contra == "logit_macro") & (sub.ic_inf > 0)]
    if len(wins_p):
        names = ", ".join(MODEL_LABELS[m].lower() for m in wins_p.modelo)
        return (
            f"Sim, com ressalvas: no período de comunicados longos, {names} superou a "
            "persistência com intervalo de 95% acima de zero."
        )
    if len(wins_m):
        return (
            "Em parte: o texto melhorou o modelo só com variáveis macro, mas nenhum modelo com "
            "texto superou de forma estatisticamente clara a regra de repetir a última decisão."
        )
    return (
        "Não, nesta amostra: o tom dos comunicados, mesmo lido por um LLM, não superou de forma "
        "estatisticamente clara a regra de repetir a última decisão nem o modelo só com "
        "variáveis macro."
    )


def llm_vs_dictionary(r: dict) -> str:
    v = r["validacao"]["mercado"]
    llm, dic = v.get("principal", {}), v.get("dicionario", {})
    if llm.get("n", 0) < 5:
        return "A comparação com o dicionário aguarda mais comunicados classificados."
    a, b = llm["spearman_revisao_focus"], dic["spearman_revisao_focus"]
    rel = (
        "mais forte que" if a > b + 0.02 else ("mais fraca que" if a < b - 0.02 else "parecida com")
    )
    return (
        f"A correlação do score do LLM com a revisão do Focus (Spearman {num(a)}) é {rel} a do "
        f"dicionário ({num(b)}) (@tbl-validacao)."
    )


# ---------------------------------------------------------------------------
# Painel de decisão (site/index.qmd)
# ---------------------------------------------------------------------------


def confidence(p: float) -> str:
    """Rótulo de confiança a partir da probabilidade da classe prevista."""
    if p >= 0.7:
        return "alta"
    if p >= 0.5:
        return "moderada"
    return "baixa"


def days_until(iso: str | None, today: pd.Timestamp | None = None) -> int | None:
    if not iso:
        return None
    today = today or pd.Timestamp.today().normalize()
    return int((pd.Timestamp(iso) - today).days)


def track_record(r: dict, n: int = 3) -> pd.DataFrame:
    """Previsão vs. resultado nas últimas `n` reuniões já realizadas.

    Usa a previsão ao vivo do workflow quando existe (a última feita antes da reunião);
    senão, a previsão fora da amostra da validação temporal do mesmo modelo, feita só
    com dados anteriores à reunião.
    """
    reun = r["reunioes"].set_index("reuniao")
    oos = r["oos"].set_index("reuniao")
    hist = r["historico"].copy()
    hist["gerado_em"] = pd.to_datetime(hist.gerado_em)
    model = r["melhor"]
    decided = reun[reun.decisao.notna() & reun.index.isin(oos.index + 1)].index[-n:]
    rows = []
    for alvo in decided:
        data = reun.at[alvo, "data"]
        live = hist[(hist.reuniao_alvo == alvo) & (hist.gerado_em < data)]
        if len(live):
            last = live.sort_values("gerado_em").iloc[-1]
            prev, prob, origem = last.previsto, last[f"p_{last.previsto}"], "ao vivo"
            focus = last.focus_previsto
        else:
            base = oos.loc[alvo - 1]
            prev = base[model]
            prob = base[f"{model}__p_{prev}"]
            origem = "backtest"
            focus = base.focus_vespera
        real = reun.at[alvo, "decisao"]
        rows.append(
            {
                "reuniao": int(alvo),
                "data": data,
                "previsto": prev,
                "prob": float(prob),
                "realizado": real,
                "selic": float(reun.at[alvo, "selic_depois"]),
                "acertou": prev == real,
                "focus": focus,
                "focus_acertou": focus == real,
                "origem": origem,
            }
        )
    return pd.DataFrame(rows)


def track_record_md(tr: pd.DataFrame) -> str:
    ok = {True: "✅ acertou", False: "❌ errou"}
    t = pd.DataFrame(
        {
            "Reunião": tr.reuniao.astype(str) + "ª",
            "Data": tr.data.dt.strftime("%d/%m/%Y"),
            "Previsão do modelo": tr.previsto + " (" + tr.prob.map(pct) + ")",
            "Decisão do Copom": tr.realizado + " → " + tr.selic.map(num) + "%",
            "Resultado": tr.acertou.map(ok),
            "Mercado (Focus)": tr.focus + " · " + tr.focus_acertou.map(ok),
            "Origem": tr.origem,
        }
    )
    return to_md(t)


def recent_accuracy(r: dict, months: int = 24) -> dict:
    """Acerto do modelo e do Focus nas reuniões dos últimos `months` meses (fora da amostra)."""
    oos = r["oos"]
    cut = oos.data.max() - pd.DateOffset(months=months)
    sub = oos[oos.data > cut]
    model = r["melhor"]
    return {
        "n": int(len(sub)),
        "modelo": float((sub[model] == sub.alvo).mean()),
        "focus": float((sub.focus_vespera == sub.alvo).mean()),
        "persistencia": float((sub.persistencia == sub.alvo).mean()),
    }


def zero_shot_sentence(r: dict, period: str = LATE) -> str:
    """Compara o LLM usado diretamente como previsor com a persistência."""
    f_llm = metric(r, period, "llm_zero_shot")
    f_per = metric(r, period, "persistencia")
    cmp = comparison(r, period, "llm_zero_shot", "persistencia")
    if cmp["ic_inf"] > 0:
        rel = "supera a persistência com intervalo de 95% acima de zero"
    elif cmp["ic_sup"] < 0:
        rel = "fica abaixo da persistência com intervalo de 95% abaixo de zero"
    else:
        rel = "não se distingue estatisticamente da persistência"
    return (
        f'Usado diretamente como previsor (o "próximo passo" sugerido), o LLM tem F1 macro de '
        f"{num(f_llm)} contra {num(f_per)} da persistência em {period.split(' (')[0]}: {rel}."
    )


def interpretation(r: dict) -> str:
    """Leitura econômica que acompanha a resposta à pergunta."""
    c = r["comparacoes"]
    sub = c[(c.periodo == LATE) & c.modelo.isin(TEXT_MODELS) & (c.contra == "persistencia")]
    if (sub.ic_inf > 0).any():
        return (
            "O texto traz informação que a regra de persistência não captura, mas a vantagem é "
            "pequena diante do consenso do mercado na véspera da reunião."
        )
    return (
        "Esse resultado é coerente com a ideia de que o comunicado é informação pública, "
        "absorvida rapidamente pelas expectativas: a mediana do Focus logo após a reunião já "
        "resume boa parte do que o texto diz."
    )
