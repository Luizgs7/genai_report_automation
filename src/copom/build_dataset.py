"""Monta a tabela com uma linha por reunião do Copom.

Para cada reunião t, calcula com informação disponível até t:
- decisão em t (a partir da meta Selic do SGS) e o alvo: decisão em t+1;
- variáveis macro (IPCA 12m, meta de inflação, expectativas Focus, câmbio);
- benchmarks de mercado (Focus para a reunião t+1, logo após t e na véspera de t+1);
- revisão da expectativa Focus na semana seguinte a t (rótulo de mercado para validar o LLM).

Saída: data/processed/reunioes.csv

Uso: python -m copom.build_dataset
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from copom.config import DECISION_TOL, FOCUS_TOL, INTERIM, PROCESSED, RAW


def classify_change(delta: float, tol: float = DECISION_TOL) -> str | float:
    """Converte uma variação em p.p. em cortar / manter / subir."""
    if pd.isna(delta):
        return np.nan
    if delta > tol:
        return "subir"
    if delta < -tol:
        return "cortar"
    return "manter"


def load_sgs(name: str) -> pd.Series:
    df = pd.read_csv(RAW / "sgs" / f"{name}.csv", parse_dates=["data"])
    return df.set_index("data")["valor"]


def selic_around(selic: pd.Series, dates: pd.Series) -> pd.DataFrame:
    """Meta vigente no dia da reunião (antes) e no primeiro dia seguinte (depois).

    No SGS 432, a nova meta passa a valer no dia seguinte ao fim da reunião.
    """
    antes, depois = [], []
    for d in dates:
        antes.append(selic.loc[:d].iloc[-1] if (selic.index <= d).any() else np.nan)
        after = selic.loc[d + pd.Timedelta(days=1) :]
        depois.append(after.iloc[0] if len(after) else np.nan)
    return pd.DataFrame({"selic_antes": antes, "selic_depois": depois}, index=dates.index)


def focus_codes(dates: pd.Series) -> pd.Series:
    """Código Focus da reunião: R{ordem no ano}/{ano}, ex.: R3/2026."""
    year = dates.dt.year
    order = dates.groupby(year).rank(method="first").astype(int)
    return "R" + order.astype(str) + "/" + year.astype(str)


def focus_value(focus: pd.DataFrame, code: str, start=None, end=None, last=True) -> float:
    """Mediana Focus para a reunião `code` observada em (start, end]; última ou primeira."""
    sel = focus[focus.Reuniao == code]
    if start is not None:
        sel = sel[sel.Data > start]
    if end is not None:
        sel = sel[sel.Data <= end]
    if sel.empty:
        return np.nan
    return float(sel.Mediana.iloc[-1] if last else sel.Mediana.iloc[0])


def latest_monthly(series: pd.Series, when: pd.Timestamp, lag_days: int = 45) -> float:
    """Último valor mensal já divulgado em `when` (IPCA sai ~10 dias após o mês)."""
    avail = series[series.index + pd.Timedelta(days=lag_days) <= when]
    return float(avail.iloc[-1]) if len(avail) else np.nan


def build() -> pd.DataFrame:
    com = pd.read_csv(INTERIM / "comunicados.csv", parse_dates=["data"])
    df = com[["reuniao", "data", "n_palavras"]].copy()

    selic = load_sgs("selic_meta")
    df = df.join(selic_around(selic, df["data"]))
    df["variacao"] = (df.selic_depois - df.selic_antes).round(4)
    df["decisao"] = df.variacao.map(classify_change)
    df["variacao_anterior"] = df.variacao.shift(1)

    # Alvo: decisão da próxima reunião
    df["reuniao_seguinte"] = df.reuniao.shift(-1)
    df["data_seguinte"] = df.data.shift(-1)
    df["alvo"] = df.decisao.shift(-1)
    df["variacao_seguinte"] = df.variacao.shift(-1)

    # Variáveis macro disponíveis no dia da reunião
    ipca = load_sgs("ipca_12m")
    meta = load_sgs("meta_inflacao")
    ptax = load_sgs("ptax_venda")
    df["ipca_12m"] = [latest_monthly(ipca, d) for d in df.data]
    df["meta_inflacao"] = [meta[meta.index.year == d.year].iloc[-1] for d in df.data]
    df["ipca_gap"] = df.ipca_12m - df.meta_inflacao
    df["juro_real_ex_post"] = df.selic_depois - df.ipca_12m

    def ptax_var(d: pd.Timestamp, days: int = 90) -> float:
        now = ptax.loc[:d]
        past = ptax.loc[: d - pd.Timedelta(days=days)]
        return float(now.iloc[-1] / past.iloc[-1] - 1) * 100 if len(past) else np.nan

    df["ptax_var_90d"] = [ptax_var(d) for d in df.data]

    focus_ipca = pd.read_csv(RAW / "focus" / "ipca_12m.csv", parse_dates=["Data"])
    fi = focus_ipca.set_index("Data")["Mediana"]
    df["focus_ipca_12m"] = [
        fi.loc[:d].iloc[-1] if (fi.index <= d).any() else np.nan for d in df.data
    ]
    df["focus_ipca_gap"] = df.focus_ipca_12m - df.meta_inflacao

    # Expectativas Focus para a reunião seguinte
    focus = pd.read_csv(RAW / "focus" / "selic_por_reuniao.csv", parse_dates=["Data"])
    df["codigo_focus"] = focus_codes(df.data)
    df["codigo_focus_seguinte"] = df.codigo_focus.shift(-1)
    # Última reunião: o código da próxima é inferido pela data em que a série SGS 432 termina
    last = df.index[-1]
    k, year = df.at[last, "codigo_focus"][1:].split("/")
    proxima = selic.index.max()
    df.at[last, "codigo_focus_seguinte"] = (
        f"R1/{proxima.year}" if proxima.year > int(year) else f"R{int(k) + 1}/{year}"
    )
    week = pd.Timedelta(days=7)
    day = pd.Timedelta(days=1)
    pos, vespera, antes, depois = [], [], [], []
    for _, r in df.iterrows():
        code = r.codigo_focus_seguinte
        # Pesquisa da semana seguinte ao anúncio de t (informação próxima à do modelo)
        pos.append(focus_value(focus, code, start=r.data, end=r.data + week))
        # Última pesquisa antes do início da reunião t+1 (teto; só se t+1 já ocorreu)
        if pd.notna(r.data_seguinte):
            vespera.append(focus_value(focus, code, end=r.data_seguinte - 2 * day))
        else:
            vespera.append(np.nan)
        # Revisão em torno de t: antes do início de t vs. até uma semana depois
        antes.append(focus_value(focus, code, end=r.data - 2 * day))
        depois.append(focus_value(focus, code, start=r.data, end=r.data + week))
    df["focus_seguinte_pos"] = pos
    df["focus_seguinte_vespera"] = vespera
    df["focus_implicito_pos"] = (df.focus_seguinte_pos - df.selic_depois).round(4)
    df["focus_implicito_vespera"] = (df.focus_seguinte_vespera - df.selic_depois).round(4)
    df["focus_revisao"] = pd.Series(depois, index=df.index) - pd.Series(antes, index=df.index)
    df["focus_revisao"] = df.focus_revisao.round(4)
    df["rotulo_mercado"] = df.focus_revisao.map(
        lambda x: (
            np.nan
            if pd.isna(x)
            else ("duro" if x > FOCUS_TOL else ("brando" if x < -FOCUS_TOL else "neutro"))
        )
    )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "reunioes.csv", index=False, date_format="%Y-%m-%d")
    print(f"Reuniões: {len(df)} | alvo conhecido: {df.alvo.notna().sum()}")
    print(df.decisao.value_counts().to_string())
    return df


if __name__ == "__main__":
    build()
