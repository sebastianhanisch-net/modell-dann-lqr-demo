"""Jeder Zweig jedes Verdikts an erfundenen Kennzahlen."""

import numpy as np
import pytest

import mdl_evaluation as E

INF = float("inf")


def _k(q90, unbrauchbar=0.0, median=None):
    return dict(median=q90 if median is None else median, q90=q90, unbrauchbar=unbrauchbar)


@pytest.mark.parametrize("m,k,code", [
    (_k(INF, 0.2), _k(INF, 0.3), "zu_wenig"),
    (_k(1.05, 0.0), _k(INF, 0.2), "modell_vorn"),
    (_k(INF, 0.2), _k(1.05), "kritiker_vorn"),
    (_k(INF, 0.2, median=1.06), _k(18.2, median=1.44), "modell_oefter_unbrauchbar"),     # Kritiker meist noch bei der Startregel
    (_k(1.0005), _k(1.0008), "gleich"),
    (_k(1.01), _k(1.02), "modell_vorn"),
    (_k(1.04), _k(1.02), "kritiker_vorn"),
    (_k(1.012), _k(1.02), "nah"),
    (_k(1.001), _k(1.0011), "nah"),                 # 0,0011 ist weniger als doppelt so weit wie 0,0010
    (_k(1.0005), _k(1.002), "modell_vorn"),
])
def test_modell_gegen_kritiker(m, k, code):
    assert E.verdict_e1(m, k)[0] == code


@pytest.mark.parametrize("z,code", [
    (dict(median=INF, q90=INF, unbrauchbar=1.0, nicht_schaetzbar=1.0), "nicht_bestimmbar"),
    (dict(median=1.1, q90=INF, unbrauchbar=0.3, nicht_schaetzbar=0.0), "oft_instabil"),
    (dict(median=1.001, q90=1.01, unbrauchbar=0.0, nicht_schaetzbar=0.0), "gut"),
    (dict(median=1.01, q90=1.10, unbrauchbar=0.05, nicht_schaetzbar=0.0), "ungenau"),
])
def test_wuerfeln(z, code):
    assert E.verdict_e2(z)[0] == code


@pytest.mark.parametrize("angelegt,befohlen,richtig,wahl,code", [
    (1.0, 1.5, 1.0, True, "b_zu_klein"),
    (2.2, 1.13, 3.2, True, "fehler_hilft"),
    (1.0, 1.01, 1.0, True, "egal"),
    (1.03, 1.37, 1.04, False, "richtiges_modell_verliert"),
    (0.99, 1.5, 1.0, False, "angelegt_richtig"),
    (0.99, 1.0, 1.0, False, "egal"),
    (1.5, 1.0, 1.0, False, "befohlen_naeher"),      # nicht "egal": befohlen läge deutlich niedriger
])
def test_stellgrenze(angelegt, befohlen, richtig, wahl, code):
    assert E.verdict_e3(angelegt, befohlen, richtig, wahl)[0] == code


@pytest.mark.parametrize("an,median,gross,re,q90,code", [
    (False, 1.0, 1.0, 1.0, 1.01, "passt"),
    (False, 1.05, 1.0, 1.0, 1.2, "zu_wenig_daten"),
    (True, 1.01, 1.0, 1.0, 1.1, "passt_hier"),
    (True, 1.45, 1.48, 1.0, 1.5, "direkt_besser"),
    (True, 1.07, 1.005, 1.0, 1.5, "mehr_daten"),
    (True, 1.45, 1.48, 1.6, 1.5, "mehr_daten"),
])
def test_saettigung(an, median, gross, re, q90, code):
    assert E.verdict_e4(an, median, gross, re, q90)[0] == code


def test_ungenau_nennt_mehr_als_zehn_prozent():
    z = dict(median=1.5, q90=2.0, unbrauchbar=0.05, nicht_schaetzbar=0.0)
    assert "in mehr als 10 % der Läufe" in E.verdict_e2(z)[2]


def test_direktes_lernen_behauptet_nicht_dass_daten_nicht_helfen():
    """Bei 16 Schritten kann mehr Daten noch helfen (1,057 auf 1,035): der Text bezieht sich nur auf 16 000 Schritte."""
    text = E.verdict_e4(True, 1.057, 1.035, 1.004, 1.2)[2]
    assert "16 000 Schritte" in text and "helfen nicht" not in text


def test_zahlen_in_den_verdikten_sind_deutsch_und_unbrauchbar_wird_benannt():
    text = E.verdict_e1(_k(INF, 0.2), _k(1.05))[2]
    assert "unbrauchbar" in text and "1,050" in text and "20 %" in text and "1.05" not in text
    assert np.isinf(E.aus_json(None)) and E.aus_json(2) == 2.0
