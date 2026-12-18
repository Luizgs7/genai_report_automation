"""Testes da montagem do dataset por reunião (sem rede)."""

import numpy as np
import pandas as pd

from copom.build_dataset import classify_change, focus_codes, latest_monthly, selic_around
from copom.model import focus_to_class


def test_classify_change():
    assert classify_change(0.5) == "subir"
    assert classify_change(-0.25) == "cortar"
    assert classify_change(0.0) == "manter"
    assert np.isnan(classify_change(np.nan))


def test_focus_to_class_usa_meio_passo():
    assert focus_to_class(0.25) == "subir"
    assert focus_to_class(-0.25) == "cortar"
    assert focus_to_class(0.1) == "manter"


def test_focus_codes_numera_reunioes_por_ano():
    dates = pd.Series(pd.to_datetime(["2025-12-10", "2026-01-28", "2026-03-18"]))
    assert focus_codes(dates).tolist() == ["R1/2025", "R1/2026", "R2/2026"]


def test_selic_around_nova_meta_vale_no_dia_seguinte():
    idx = pd.date_range("2026-09-14", "2026-09-19")
    selic = pd.Series([14.0, 14.0, 14.0, 13.75, 13.75, 13.75], index=idx)
    out = selic_around(selic, pd.Series([pd.Timestamp("2026-09-16")]))
    assert out.selic_antes.iloc[0] == 14.0
    assert out.selic_depois.iloc[0] == 13.75


def test_latest_monthly_respeita_defasagem_de_divulgacao():
    serie = pd.Series([4.0, 5.0], index=pd.to_datetime(["2026-01-01", "2026-02-01"]))
    # Em 10/03 o IPCA de fevereiro (divulgado ~10/03) ainda não é considerado
    assert latest_monthly(serie, pd.Timestamp("2026-03-10")) == 4.0
    assert latest_monthly(serie, pd.Timestamp("2026-03-20")) == 5.0
