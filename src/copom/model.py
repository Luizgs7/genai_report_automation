"""Modelos para prever a decisão da próxima reunião e validação temporal (walk-forward).

Para cada reunião de teste i, o modelo é treinado com todas as reuniões anteriores cujo
resultado já era conhecido (janela expansiva) e prevê a decisão de i+1. Nada é embaralhado.

Saídas:
- data/processed/predicoes_oos.csv: previsões fora da amostra de todos os modelos.
- data/processed/metricas.csv: métricas por modelo e período, com IC bootstrap.
- data/processed/comparacoes.csv: diferenças pareadas de F1 macro (bootstrap).

Uso: python -m copom.model
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from copom.config import DECISIONS, MIN_TRAIN, PROCESSED
from copom.features import DICT, LLM, MACRO, load_features
from copom.text_features import tfidf_svd

FOCUS_STEP = 0.125  # metade do passo usual de 0,25 p.p.

# Conjuntos de features dos modelos de ML
FEATURE_SETS: dict[str, tuple[list[str], bool]] = {
    # nome: (colunas numéricas, usa TF-IDF do texto?)
    "logit_macro": (MACRO, False),
    "logit_macro_dic": (MACRO + DICT, False),
    "logit_macro_tfidf": (MACRO, True),
    "logit_macro_llm": (MACRO + LLM, False),
    "logit_macro_llm_dic": (MACRO + LLM + DICT, False),
    "gb_macro_llm": (MACRO + LLM, False),
}

MODEL_LABELS = {
    "persistencia": "Baseline: repete a última decisão",
    "majoritaria": "Baseline: classe majoritária",
    "llm_zero_shot": "LLM zero-shot (próximo passo sugerido)",
    "focus_pos": "Focus após a reunião t",
    "focus_vespera": "Focus na véspera de t+1 (teto)",
    "logit_macro": "Logística: macro",
    "logit_macro_dic": "Logística: macro + dicionário",
    "logit_macro_tfidf": "Logística: macro + TF-IDF",
    "logit_macro_llm": "Logística: macro + tom LLM",
    "logit_macro_llm_dic": "Logística: macro + tom LLM + dicionário",
    "gb_macro_llm": "Gradient boosting: macro + tom LLM",
}
ML_MODELS = list(FEATURE_SETS)


def focus_to_class(x: float) -> str | float:
    if pd.isna(x):
        return np.nan
    return "subir" if x > FOCUS_STEP else ("cortar" if x < -FOCUS_STEP else "manter")


def make_model(name: str) -> Pipeline:
    cols, use_text = FEATURE_SETS[name]
    transformers = [("num", StandardScaler(), cols)]
    if use_text:
        transformers.append(("txt", tfidf_svd(n_components=10), "texto"))
    pre = ColumnTransformer(transformers)
    if name.startswith("gb_"):
        clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=150, class_weight="balanced", random_state=0
        )
    else:
        clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000)
    return Pipeline([("pre", pre), ("clf", clf)])


def walk_forward(df: pd.DataFrame, min_train: int = MIN_TRAIN) -> pd.DataFrame:
    """Previsões fora da amostra com janela expansiva."""
    known = df[df.alvo.notna()].reset_index(drop=True)
    rows = []
    for i in range(min_train, len(known)):
        train, test = known.iloc[:i], known.iloc[[i]]
        rec = {
            "reuniao": int(test.reuniao.iloc[0]),
            "data": test.data.iloc[0],
            "alvo": test.alvo.iloc[0],
        }
        rec["persistencia"] = test.decisao.iloc[0]
        rec["majoritaria"] = train.alvo.mode().iloc[0]
        passo = test.llm_proximo_passo.iloc[0]
        rec["llm_zero_shot"] = passo if passo in DECISIONS else "manter"
        rec["focus_pos"] = focus_to_class(test.focus_implicito_pos.iloc[0])
        rec["focus_vespera"] = focus_to_class(test.focus_implicito_vespera.iloc[0])
        for name in ML_MODELS:
            model = make_model(name).fit(train, train.alvo)
            proba = model.predict_proba(test)[0]
            classes = list(model.classes_)
            rec[name] = classes[int(np.argmax(proba))]
            for c in DECISIONS:
                rec[f"{name}__p_{c}"] = proba[classes.index(c)] if c in classes else 0.0
        rows.append(rec)
    return pd.DataFrame(rows)


def macro_f1(y, p) -> float:
    return f1_score(y, p, labels=DECISIONS, average="macro", zero_division=0)


def bootstrap_ci(y, p, metric=macro_f1, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    stats = [metric(y[idx], p[idx]) for idx in rng.integers(0, len(y), (n, len(y)))]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired_diff(y, a, b, n: int = 2000, seed: int = 0) -> dict:
    """Diferença de F1 macro (a - b) com IC 95% e P(a <= b) por bootstrap pareado."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, a, b))
    diffs = []
    for idx in rng.integers(0, len(y), (n, len(y))):
        diffs.append(macro_f1(y[idx], a[idx]) - macro_f1(y[idx], b[idx]))
    diffs = np.array(diffs)
    return {
        "diferenca": macro_f1(y, a) - macro_f1(y, b),
        "ic_inf": float(np.percentile(diffs, 2.5)),
        "ic_sup": float(np.percentile(diffs, 97.5)),
        "p_nao_melhor": float((diffs <= 0).mean()),
    }


def metrics_table(oos: pd.DataFrame, period: str) -> pd.DataFrame:
    rows = []
    for name in MODEL_LABELS:
        y, p = oos.alvo, oos[name]
        lo, hi = bootstrap_ci(y, p)
        rows.append(
            {
                "periodo": period,
                "modelo": name,
                "descricao": MODEL_LABELS[name],
                "n": len(y),
                "acuracia": accuracy_score(y, p),
                "acuracia_balanceada": balanced_accuracy_score(y, p),
                "f1_macro": macro_f1(y, p),
                "f1_ic_inf": lo,
                "f1_ic_sup": hi,
            }
        )
    return pd.DataFrame(rows)


PERIODS = {"2012-2026 (todos os testes)": None, "2017-2026 (comunicados longos)": "2017-01-01"}


def evaluate(oos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, comps = [], []
    for label, start in PERIODS.items():
        sub = oos if start is None else oos[oos.data >= start]
        metrics.append(metrics_table(sub, label))
        for a in ML_MODELS + ["llm_zero_shot", "focus_pos"]:
            for b in ["persistencia", "logit_macro"]:
                if a == b:
                    continue
                comps.append(
                    {
                        "periodo": label,
                        "modelo": a,
                        "contra": b,
                        **paired_diff(sub.alvo, sub[a], sub[b]),
                    }
                )
    return pd.concat(metrics, ignore_index=True), pd.DataFrame(comps)


def best_ml_model(metrics: pd.DataFrame) -> str:
    full = metrics[(metrics.periodo == next(iter(PERIODS))) & metrics.modelo.isin(ML_MODELS)]
    return str(full.sort_values(["f1_macro", "acuracia"], ascending=False).modelo.iloc[0])


def main() -> None:
    df = load_features()
    oos = walk_forward(df)
    metrics, comps = evaluate(oos)
    oos.to_csv(PROCESSED / "predicoes_oos.csv", index=False, date_format="%Y-%m-%d")
    metrics.round(4).to_csv(PROCESSED / "metricas.csv", index=False)
    comps.round(4).to_csv(PROCESSED / "comparacoes.csv", index=False)
    cols = ["periodo", "modelo", "acuracia", "f1_macro", "f1_ic_inf", "f1_ic_sup"]
    print(metrics[cols].round(3).to_string(index=False))
    print(f"Melhor modelo de ML: {best_ml_model(metrics)}")


if __name__ == "__main__":
    main()
