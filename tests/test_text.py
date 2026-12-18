"""Testes das funções de texto e de parsing (sem rede)."""

import pytest

from copom.collect_copom import html_to_text
from copom.llm_tone import parse_response
from copom.text_features import dictionary_score, normalize, similarity_with_previous


def test_html_to_text_remove_tags_e_espacos_invisiveis():
    html = "<div><p>\u200bO Copom <em>decidiu</em>\xa0manter</p><p>a taxa.</p></div>"
    assert html_to_text(html) == "O Copom decidiu manter a taxa."


def test_normalize_remove_acentos():
    assert normalize("Elevação  da TAXA") == "elevacao da taxa"


def test_dictionary_score_sinal():
    _, _, duro = dictionary_score("Riscos altistas e pressões inflacionárias exigem vigilância.")
    _, _, brando = dictionary_score("A desinflação permite a flexibilização e cortes adicionais.")
    assert duro > 0 > brando


def test_similaridade_primeiro_e_nan_e_identico_e_um():
    sims = similarity_with_previous(["inflação alta", "inflação alta", "atividade fraca"])
    assert sims[0] != sims[0]  # NaN
    assert sims[1] == pytest.approx(1.0)
    assert sims[2] < 0.5


def test_parse_response_valida_e_normaliza():
    out = parse_response('texto antes {"tom": "Duro", "score": 1.6, "proximo_passo": "x"} depois')
    assert out == {"tom": "duro", "score": 2, "proximo_passo": "indefinido", "justificativa": ""}


@pytest.mark.parametrize(
    "payload",
    ['{"tom": "agressivo", "score": 1}', '{"tom": "duro", "score": 5}', "sem json"],
)
def test_parse_response_rejeita_saidas_invalidas(payload):
    with pytest.raises((ValueError, KeyError)):
        parse_response(payload)
