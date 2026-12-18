"""Features de texto dos comunicados que não dependem de LLM.

- Score de dicionário (baseline de tom): (duros - brandos) / (duros + brandos + 1).
- Similaridade de cosseno com o comunicado anterior (frequência de termos, sem IDF,
  para não usar estatísticas de documentos futuros).
- Função para TF-IDF + SVD, ajustada dentro de cada janela de treino em model.py.

Uso: python -m copom.text_features
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline

from copom.config import INTERIM

# Dicionário pequeno e transparente, escrito a partir do vocabulário típico do Copom.
# Termos sem acento e em minúsculas; casam como prefixo de palavra.
DUROS = [
    "elevacao da taxa",
    "elevar a taxa",
    "elevou a taxa",
    "aumentar a taxa",
    "aumento da taxa",
    "ajuste adicional",
    "ajustes adicionais",
    "aperto",
    "pressoes inflacionarias",
    "riscos altistas",
    "risco altista",
    "assimetria altista",
    "desancoragem",
    "desancorada",
    "vigilancia",
    "vigilante",
    "nao hesitara",
    "contracionista",
    "persistencia inflacionaria",
    "acima da meta",
    "deterioracao das expectativas",
    "mais restritiva",
    "inflacao corrente elevada",
    "firmeza",
]
BRANDOS = [
    "reducao da taxa",
    "reduzir a taxa",
    "reduziu a taxa",
    "flexibilizacao",
    "afrouxamento",
    "corte",
    "cortes",
    "desaceleracao",
    "arrefecimento",
    "desinflacao",
    "convergencia da inflacao",
    "ancoragem",
    "ancoradas",
    "ociosidade",
    "riscos baixistas",
    "risco baixista",
    "assimetria baixista",
    "abaixo da meta",
    "estimulo",
    "moderacao",
    "recuo da inflacao",
    "queda da inflacao",
    "espaco para",
]

STOPWORDS_PT = """a ao aos as até com como da das de do dos e é em entre essa esse esta este
foi há isso já mais mas na nas no nos o os ou para pela pelas pelo pelos por que se sem ser
seu sua são também um uma à às ainda bem cada desde estão está foram muito nesse neste
nessa nesta num numa onde quando qual sobre sua seus suas tem ter têm vez""".split()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text)


def count_terms(text: str, terms: list[str]) -> int:
    norm = normalize(text)
    return sum(len(re.findall(r"\b" + re.escape(t), norm)) for t in terms)


def dictionary_score(text: str) -> tuple[int, int, float]:
    h, d = count_terms(text, DUROS), count_terms(text, BRANDOS)
    return h, d, (h - d) / (h + d + 1)


def similarity_with_previous(texts: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(use_idf=False, stop_words=STOPWORDS_PT, ngram_range=(1, 2))
    m = vec.fit_transform(texts)
    sims = [np.nan] + [float(cosine_similarity(m[i - 1], m[i])[0, 0]) for i in range(1, m.shape[0])]
    return np.array(sims)


def tfidf_svd(n_components: int = 10, random_state: int = 0):
    """Pipeline TF-IDF + SVD (LSA) usado como bloco de features dentro do modelo."""
    return make_pipeline(
        TfidfVectorizer(
            stop_words=STOPWORDS_PT, ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True
        ),
        TruncatedSVD(n_components=n_components, random_state=random_state),
    )


def build() -> pd.DataFrame:
    com = pd.read_csv(INTERIM / "comunicados.csv")
    scores = com.texto.map(dictionary_score)
    out = pd.DataFrame(
        {
            "reuniao": com.reuniao,
            "dic_duros": [s[0] for s in scores],
            "dic_brandos": [s[1] for s in scores],
            "dic_score": [round(s[2], 4) for s in scores],
            "sim_anterior": similarity_with_previous(com.texto.tolist()).round(4),
        }
    )
    out.to_csv(INTERIM / "text_features.csv", index=False)
    print(f"Features de texto: {len(out)} comunicados")
    return out


if __name__ == "__main__":
    build()
