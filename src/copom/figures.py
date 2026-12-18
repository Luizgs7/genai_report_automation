"""Figuras do relatório e do README (PNG estático em reports/figures/).

Uso: python -m copom.figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from copom.config import DECISIONS, FIGURES, PREDICTIONS, PROCESSED  # noqa: E402
from copom.features import load_features  # noqa: E402
from copom.model import MODEL_LABELS, best_ml_model  # noqa: E402

# Paleta de referência (skill dataviz): par divergente azul <-> vermelho, neutro cinza
BLUE, RED, GRAY, NEUTRAL = "#257de0", "#ec4647", "#9c9c9c", "#d9d9d9"
TEXT, TEXT2 = "#191919", "#666666"
DECISION_COLORS = {"cortar": BLUE, "manter": GRAY, "subir": RED}
SEQ_BLUES = ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": NEUTRAL,
        "axes.labelcolor": TEXT2,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#efefef",
        "grid.linewidth": 0.8,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def fig_panorama(df: pd.DataFrame) -> None:
    """Selic, tamanho dos comunicados e tom do LLM no tempo (painéis com eixo x comum)."""
    fig, axes = plt.subplots(
        3, 1, figsize=(9, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1]}
    )
    ax = axes[0]
    ax.step(df.data, df.selic_depois, where="post", color=TEXT, linewidth=2)
    for dec, color in DECISION_COLORS.items():
        sub = df[df.decisao == dec]
        ax.scatter(
            sub.data,
            sub.selic_depois,
            s=16,
            color=color,
            label=dec,
            zorder=3,
            edgecolor="white",
            linewidth=0.8,
        )
    ax.set_title("Meta Selic após cada reunião (% a.a.)")
    ax.legend(title="Decisão", frameon=False, ncol=3, loc="upper right")

    ax = axes[1]
    ax.bar(df.data, df.n_palavras, width=25, color=BLUE)
    ax.set_title("Tamanho do comunicado (palavras)")
    ax.axvline(pd.Timestamp("2016-06-01"), color=TEXT2, linestyle=":", linewidth=1)
    ax.annotate(
        "a partir de 2016, os comunicados\npassam a detalhar cenário e riscos",
        (pd.Timestamp("2016-01-01"), 950),
        fontsize=8,
        color=TEXT2,
        va="top",
        ha="right",
    )

    ax = axes[2]
    sub = df[df.llm_disponivel]
    colors = [RED if s > 0 else (BLUE if s < 0 else GRAY) for s in sub.llm_score]
    ax.bar(sub.data, sub.llm_score, width=25, color=colors)
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    ax.set_yticks([-2, -1, 0, 1, 2], ["-2\nbrando", "-1", "0", "+1", "+2\nduro"])
    ax.set_title("Tom do comunicado segundo o LLM (principal)")
    ax.set_xlim(df.data.min() - pd.Timedelta(days=60), df.data.max() + pd.Timedelta(days=60))
    fig.tight_layout()
    fig.savefig(FIGURES / "panorama.png")
    plt.close(fig)


def fig_modelos(metrics: pd.DataFrame) -> None:
    """F1 macro com IC 95% por modelo, nos dois períodos de teste (dois painéis)."""
    periods = list(metrics.periodo.unique())
    order = list(MODEL_LABELS)
    fig, axes = plt.subplots(1, len(periods), figsize=(10, 5), sharey=True)
    for ax, period in zip(np.atleast_1d(axes), periods, strict=True):
        m = metrics[metrics.periodo == period].set_index("modelo").loc[order]
        y = np.arange(len(order))[::-1]
        ref = m.loc["persistencia", "f1_macro"]
        ax.axvline(ref, color=TEXT2, linestyle=":", linewidth=1)
        is_text = [("llm" in n or "dic" in n or "tfidf" in n) for n in order]
        colors = [
            RED if t else (GRAY if n.startswith(("persist", "major", "focus")) else BLUE)
            for n, t in zip(order, is_text, strict=True)
        ]
        ax.hlines(y, m.f1_ic_inf, m.f1_ic_sup, color=colors, linewidth=2)
        ax.scatter(m.f1_macro, y, color=colors, s=40, zorder=3, edgecolor="white")
        for yi, v in zip(y, m.f1_macro, strict=True):
            ax.annotate(
                f"{v:.2f}",
                (v, yi),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=TEXT2,
            )
        ax.set_title(period)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("F1 macro (IC 95% bootstrap)")
    np.atleast_1d(axes)[0].set_yticks(np.arange(len(order))[::-1], [MODEL_LABELS[n] for n in order])
    fig.text(
        0.01,
        -0.02,
        "Cinza: baselines e Focus · Azul: modelo só com variáveis macro · "
        "Vermelho: modelos com texto · Pontilhado: persistência",
        fontsize=8,
        color=TEXT2,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "modelos.png")
    plt.close(fig)


def fig_confusao(oos: pd.DataFrame, name: str) -> None:
    cm = confusion_matrix(oos.alvo, oos[name], labels=DECISIONS)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", SEQ_BLUES)
    ax.imshow(cm, cmap=cmap)
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() * 0.55 else TEXT,
                fontsize=11,
            )
    ax.set_xticks(range(3), DECISIONS)
    ax.set_yticks(range(3), DECISIONS)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Realizado")
    ax.set_title(f"Matriz de confusão: {MODEL_LABELS[name]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "confusao.png")
    plt.close(fig)


def plot_proxima(pred: dict, title: bool = True):
    """Barras horizontais com as probabilidades da próxima reunião; devolve a figura."""
    probs = pred["probabilidades"]
    fig, ax = plt.subplots(figsize=(6, 2.2))
    y = np.arange(3)[::-1]
    vals = [probs[c] for c in DECISIONS]
    ax.barh(y, vals, color=[DECISION_COLORS[c] for c in DECISIONS], height=0.55)
    for yi, v in zip(y, vals, strict=True):
        ax.text(v + 0.01, yi, f"{v:.0%}", va="center", color=TEXT, fontsize=10)
    ax.set_yticks(y, DECISIONS)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    if title:
        data = pred["data_alvo"] or "data a definir"
        ax.set_title(f"Próxima reunião ({pred['reuniao_alvo']}ª, {data}): probabilidades do modelo")
    fig.tight_layout()
    return fig


def fig_proxima(pred: dict) -> None:
    fig = plot_proxima(pred)
    fig.savefig(FIGURES / "proxima_reuniao.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(PROCESSED / "metricas.csv")
    oos = pd.read_csv(PROCESSED / "predicoes_oos.csv")
    pred = json.loads((PREDICTIONS / "proxima_reuniao.json").read_text())
    fig_panorama(load_features(all_rows=True))
    fig_modelos(metrics)
    fig_confusao(oos, best_ml_model(metrics))
    fig_proxima(pred)
    print(f"Figuras salvas em {FIGURES}")


if __name__ == "__main__":
    main()
