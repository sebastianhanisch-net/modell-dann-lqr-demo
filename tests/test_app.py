"""AppTest: Standard, jedes Preset mit seiner Verdikt-Zeile, Permalink, Reglergrenzen, Experimente, PDF."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import mdl_constants as C
import mdl_evaluation as E

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app(**params) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in params.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at):
    return [e.value for art in ("success", "info", "warning", "error") for e in getattr(at, art)]


def _verdikt_e1(name, n, sigma):
    v = E.vergleich(name, n, sigma)
    return E.verdict_e1(v["modell"], v["kritiker"])


def test_standard_zeigt_die_kernfrage_mit_verdikt():
    at = _app()
    code, art, text = _verdikt_e1(C.DEFAULT_STRECKE, C.DEFAULT_N, C.DEFAULT_SIGMA)
    assert text in _texte(at)
    labels = {m.label: m.value for m in at.metric}
    assert set(labels) >= {"J/J* Modell, dieser Lauf", "q90 J/J* Modell", "unbrauchbar: Kritiker"}
    assert any("ab 10 000 Schritten; mit der für 4 000 abgestimmten bei diesen drei Seeds bis 16 000 Schritte nicht." in m.value for m in at.markdown)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_liefert_seine_verdikt_zeile(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    p = C.PRESETS[name]
    code, art, text = _verdikt_e1(p["strecke"], p["n"], p["sigma_e"])
    assert code == C.PRESET_VERDIKT[name]
    assert text in [e.value for e in getattr(at, art)]


def test_permalink_wird_uebernommen_begrenzt_und_eingerastet():
    at = _app(strecke="doppelwagen", n="100", sigma="0.9", seed="999999")
    assert at.sidebar.selectbox(key="strecke_wahl").value == "doppelwagen"
    assert at.sidebar.select_slider(key="n_slider").value == 96
    assert at.sidebar.select_slider(key="sigma_slider").value == 1.0
    assert at.sidebar.number_input(key="seed_input").value == C.SEED_MAX


def test_permalink_ignoriert_unsinn():
    at = _app(strecke="traktor", n="viele", sigma="nan", seed="x")
    assert at.sidebar.selectbox(key="strecke_wahl").value == C.DEFAULT_STRECKE
    assert at.sidebar.select_slider(key="n_slider").value == C.DEFAULT_N
    assert at.sidebar.select_slider(key="sigma_slider").value == C.DEFAULT_SIGMA


@pytest.mark.parametrize("strecke,n,sigma", [("skalar", 3, 0.1), ("wagen", 4000, 0.1), ("doppelwagen", 3, 2.0), ("doppelwagen", 4000, 2.0)])
def test_reglergrenzen_ohne_fehler(strecke, n, sigma):
    at = _app()
    at.sidebar.selectbox(key="strecke_wahl").set_value(strecke)
    at.sidebar.select_slider(key="n_slider").set_value(n)
    at.sidebar.select_slider(key="sigma_slider").set_value(sigma)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert _verdikt_e1(strecke, n, sigma)[2] in _texte(at)


@pytest.mark.parametrize("sigma,s,n", [(0.0, 0.5, 64), (2.0, 0.05, 4000), (0.01, 3.0, 16)])
def test_experiment_wuerfeln_an_den_grenzen(sigma, s, n):
    at = _app()
    at.select_slider(key="e2_sigma").set_value(sigma)
    at.select_slider(key="e2_s").set_value(s)
    at.select_slider(key="e2_n").set_value(n)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert E.verdict_e2(E.zeichnen_e2(sigma, s, n))[2] in _texte(at)


def test_ohne_wuerfeln_ist_der_start_des_experiments_nicht_bestimmbar():
    at = _app()
    assert any("nicht bestimmbar" in t for t in [e.value for e in at.error])


@pytest.mark.parametrize("u_max,befohlen", [(C.E3_UMAX[0], False), (C.E3_UMAX[0], True), (C.E3_UMAX[-1], True)])
def test_experiment_stellgrenze(u_max, befohlen):
    at = _app()
    at.select_slider(key="e3_umax").set_value(u_max)
    at.checkbox(key="e3_befohlen").set_value(befohlen)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("sigma,n,an", [(0.1, 16, True), (2.0, 16000, True), (1.0, 1000, False)])
def test_experiment_saettigung(sigma, n, an):
    at = _app()
    at.select_slider(key="e4_sigma").set_value(sigma)
    at.select_slider(key="e4_n").set_value(n)
    at.toggle(key="e4_an").set_value(an)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]


def test_pdf_erst_auf_klick():
    at = _app()
    assert "pdf" not in at.session_state
    at.button(key="pdf_knopf").click().run()
    assert not at.exception
    schluessel, bytes_ = at.session_state["pdf"]
    assert bytes_[:4] == b"%PDF" and schluessel == (C.DEFAULT_STRECKE, C.DEFAULT_N, C.DEFAULT_SIGMA, C.DEFAULT_SEED)
