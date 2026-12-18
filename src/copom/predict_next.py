"""Previsão da decisão da próxima reunião do Copom.

Retreina o melhor modelo de ML da validação temporal com todo o histórico conhecido e o
aplica à reunião mais recente. Registra a previsão em data/predictions/history.csv e
preenche o resultado das previsões anteriores quando a reunião-alvo já ocorreu.

Data da próxima reunião: lida de data/raw/copom_calendario.csv (colunas reuniao, data),
se existir; senão, inferida do último dia da série SGS 432, que o Banco Central publica
até a data da reunião seguinte.

Uso: python -m copom.predict_next [--no-history]
  --no-history: não grava no histórico (execuções de verificação, como em push e PR)
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import pandas as pd

from copom.config import DECISIONS, PREDICTIONS, PROCESSED, RAW
from copom.features import load_features
from copom.model import MODEL_LABELS, best_ml_model, focus_to_class, make_model

HISTORY = PREDICTIONS / "history.csv"
LATEST = PREDICTIONS / "proxima_reuniao.json"


def next_meeting_date(last_meeting: int, last_date: pd.Timestamp) -> tuple[pd.Timestamp, str]:
    cal_path = RAW / "copom_calendario.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path, parse_dates=["data"])
        row = cal[cal.reuniao == last_meeting + 1]
        if len(row):
            return row.data.iloc[0], "calendário oficial (data/raw/copom_calendario.csv)"
    selic = pd.read_csv(RAW / "sgs" / "selic_meta.csv", parse_dates=["data"])
    end = selic.data.max()
    if end > last_date:
        return end, "inferida do fim da série SGS 432"
    return pd.NaT, "indisponível"


def next_focus_code(last_code: str, next_date: pd.Timestamp) -> str:
    k, year = last_code[1:].split("/")
    if pd.notna(next_date) and next_date.year > int(year):
        return f"R1/{next_date.year}"
    return f"R{int(k) + 1}/{year}"


def main(save_history: bool = True) -> dict:
    df = load_features()
    metrics = pd.read_csv(PROCESSED / "metricas.csv")
    name = best_ml_model(metrics)

    known = df[df.alvo.notna()]
    last = df.iloc[-1]
    if pd.notna(last.alvo):
        raise RuntimeError("A última reunião já tem alvo conhecido: dados desatualizados?")

    model = make_model(name).fit(known, known.alvo)
    proba = dict(zip(model.classes_, model.predict_proba(df.iloc[[-1]])[0], strict=True))
    proba = {c: float(proba.get(c, 0.0)) for c in DECISIONS}
    previsto = max(proba, key=proba.get)

    nxt_date, date_source = next_meeting_date(int(last.reuniao), last.data)
    code = next_focus_code(last.codigo_focus, nxt_date)
    focus = pd.read_csv(RAW / "focus" / "selic_por_reuniao.csv", parse_dates=["Data"])
    fsel = focus[focus.Reuniao == code].sort_values("Data")
    focus_med = float(fsel.Mediana.iloc[-1]) if len(fsel) else float("nan")
    focus_data = fsel.Data.iloc[-1].strftime("%Y-%m-%d") if len(fsel) else None
    focus_prev = focus_to_class(focus_med - last.selic_depois)

    # Coeficientes da logística: quais variáveis mais pesaram na classe prevista
    pesos = {}
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        names = model.named_steps["pre"].get_feature_names_out()
        x = model.named_steps["pre"].transform(df.iloc[[-1]])[0]
        idx = list(clf.classes_).index(previsto)
        contrib = clf.coef_[idx] * x
        top = sorted(zip(names, contrib, strict=True), key=lambda t: -abs(t[1]))[:5]
        pesos = {n.split("__")[-1]: round(float(v), 3) for n, v in top}

    result = {
        "gerado_em": date.today().isoformat(),
        "reuniao_base": int(last.reuniao),
        "data_reuniao_base": last.data.strftime("%Y-%m-%d"),
        "selic_atual": float(last.selic_depois),
        "reuniao_alvo": int(last.reuniao) + 1,
        "data_alvo": nxt_date.strftime("%Y-%m-%d") if pd.notna(nxt_date) else None,
        "fonte_data_alvo": date_source,
        "codigo_focus": code,
        "modelo": name,
        "descricao_modelo": MODEL_LABELS[name],
        "probabilidades": {k: round(v, 4) for k, v in proba.items()},
        "previsto": previsto,
        "persistencia": last.decisao,
        "focus_mediana": focus_med,
        "focus_data": focus_data,
        "focus_previsto": focus_prev,
        "llm_modelo": None if not last.llm_disponivel else last.llm_modelo,
        "llm_tom": None if not last.llm_disponivel else last.llm_tom,
        "llm_score": None if not last.llm_disponivel else float(last.llm_score),
        "llm_proximo_passo": None if not last.llm_disponivel else last.llm_proximo_passo,
        "llm_justificativa": None if not last.llm_disponivel else last.llm_justificativa,
        "contribuicoes": pesos,
    }
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    LATEST.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    if save_history:
        update_history(result, df)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def update_history(result: dict, df: pd.DataFrame) -> pd.DataFrame:
    row = {
        "gerado_em": result["gerado_em"],
        "reuniao_alvo": result["reuniao_alvo"],
        "data_alvo": result["data_alvo"],
        "modelo": result["modelo"],
        **{f"p_{c}": result["probabilidades"][c] for c in DECISIONS},
        "previsto": result["previsto"],
        "persistencia": result["persistencia"],
        "focus_previsto": result["focus_previsto"],
        "realizado": None,
    }
    hist = pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame(columns=list(row))
    same = (hist.gerado_em == row["gerado_em"]) & (hist.reuniao_alvo == row["reuniao_alvo"])
    hist = pd.concat([hist[~same], pd.DataFrame([row])], ignore_index=True)
    # Preenche o resultado das reuniões que já aconteceram
    decided = df.set_index("reuniao").decisao.dropna().to_dict()
    hist["realizado"] = hist.reuniao_alvo.map(decided).astype(object)
    hist.to_csv(HISTORY, index=False)
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-history", action="store_true")
    main(save_history=not ap.parse_args().no_history)
