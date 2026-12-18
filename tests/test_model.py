"""Testes do desenho da validação temporal (sem rede).

Os dados aqui são pequenos fixtures de teste, não fazem parte da análise.
"""

import numpy as np
import pandas as pd

from copom.features import MACRO
from copom.model import paired_diff, walk_forward


def fixture(n=30, seed=0):
    rng = np.random.default_rng(seed)
    dec = rng.choice(["cortar", "manter", "subir"], size=n + 1)
    df = pd.DataFrame({c: rng.normal(size=n + 1) for c in MACRO})
    df["reuniao"] = np.arange(n + 1)
    df["data"] = pd.date_range("2010-01-01", periods=n + 1, freq="45D")
    df["decisao"] = dec
    df["alvo"] = pd.Series(dec).shift(-1)
    df["llm_score"] = rng.integers(-2, 3, size=n + 1).astype(float)
    df["llm_proximo_passo"] = "manter"
    df["dic_score"] = rng.normal(size=n + 1)
    df["sim_anterior"] = rng.uniform(size=n + 1)
    vocab = ["inflação", "juros", "atividade", "câmbio", "riscos", "expectativas", "emprego"]
    df["texto"] = [" ".join(rng.choice(vocab, size=12)) for _ in range(n + 1)]
    df["focus_implicito_pos"] = 0.0
    df["focus_implicito_vespera"] = 0.0
    return df


def test_walk_forward_so_preve_o_futuro():
    df = fixture()
    oos = walk_forward(df, min_train=20)
    # Testa só as reuniões após a janela inicial com alvo conhecido (a última fica fora)
    assert oos.reuniao.tolist() == list(range(20, 30))
    assert (oos.persistencia == df.set_index("reuniao").loc[oos.reuniao, "decisao"].values).all()
    probs = oos.filter(like="logit_macro__p_").sum(axis=1)
    assert np.allclose(probs, 1.0)


def test_paired_diff_modelos_iguais_tem_diferenca_zero():
    y = ["manter", "subir", "cortar", "manter"]
    res = paired_diff(y, y, y, n=50)
    assert res["diferenca"] == 0
    assert res["p_nao_melhor"] == 1.0
