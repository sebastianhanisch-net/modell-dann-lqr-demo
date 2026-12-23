"""Jede Zahl der README: aus der vorgerechneten Datei (die Stichproben in test_daten.py und `--check` sichern, dass sie zum Code passt)
oder direkt nachgerechnet."""

import numpy as np
import pytest

import mdl_constants as C
import mdl_evaluation as E
import mdl_lspi
import mdl_verfahren as v

D = E.daten()


def _zeile(name, sigma, n, wer):
    k = D["e1"][name][str(sigma)]
    z = k[wer][k["n"].index(n)]
    return E.aus_json(z[0]), E.aus_json(z[1]), z[2]


S = D["schwellen"]


def _spanne(zellen):
    assert all(x is not None for x in zellen)
    return min(zellen), max(zellen)


@pytest.mark.parametrize("strecke,sigma,modell,kritiker", [
    ("wagen", 2.0, (6, 8), (16, 20)), ("wagen", 1.0, (10, 12), (32, 40)), ("wagen", 0.3, (40, 56), (256, 384)),
    ("doppelwagen", 2.0, (12, 14), (48, 48)), ("doppelwagen", 1.0, (24, 24), (96, 96)), ("doppelwagen", 0.3, (80, 96), (1000, 1000)),
    ("skalar", 2.0, (12, 14), (28, 28)), ("skalar", 1.0, (28, 40), (56, 80)), ("skalar", 0.3, (80, 160), (512, 1000))])
def test_schritte_bis_q90_102(strecke, sigma, modell, kritiker):
    assert _spanne(S["modell"][f"{strecke}|{sigma}"]) == modell
    assert _spanne(S["kritiker"][f"{strecke}|{sigma}"]) == kritiker


def test_zufalls_seeds_der_schwellen_und_in_33_paaren_mindestens_doppelt_so_viele():
    paare = [(m, k) for key in S["modell"] for m, k in zip(S["modell"][key], S["kritiker"][key])]
    assert len(paare) == 33 and all(k >= 2 * m for m, k in paare)
    for key, werte in S["modell"].items():
        assert len(werte) == (5 if key.startswith("wagen") else 3)
    assert C.SEEDS_SCHWELLEN == (1000, 2000, 3000, 4000, 5000) and C.SEEDS_SCHWELLEN_ANDERE == (1000, 2000, 3000)
    assert (S["raster"][0], S["raster"][-1]) == (4, 1000)


def _ab_ganzzahlig(st, rechnen, bis):
    """Wie die Schwellen der Daten, aber über jede ganze Schrittzahl von 4 bis `bis`."""
    ns = list(range(4, bis + 1))
    K = rechnen(ns)
    ab = None
    for n in ns:
        if E.kennzahlen(v.kosten_verhaeltnis(st, K[n]))["q90"] <= C.SCHWELLE:
            ab = n if ab is None else ab
        else:
            ab = None
    return ab


@pytest.mark.parametrize("sigma,seed,modell,kritiker", [(1.0, 2000, 28, 54), (2.0, 1000, 14, 27), (2.0, 3000, 13, 25)])
def test_mit_jeder_ganzen_schrittzahl_sind_es_bei_drei_paaren_nur_gut_das_1_9_fache(sigma, seed, modell, kritiker):
    st = E.strecke("skalar")
    K0 = E.start_regel(st)
    laeufe = np.arange(C.LAEUFE_MODELL)
    assert _ab_ganzzahlig(st, lambda ns: v.modell_lqr(st, K0, ns, laeufe, seed, sigma_e=sigma), 2 * modell + 20) == modell
    assert _ab_ganzzahlig(st, lambda ns: mdl_lspi.kritiker_offline(st, K0, ns, laeufe, seed, sigma_e=sigma), 2 * kritiker) == kritiker
    assert 1.9 < kritiker / modell < 2.0


def test_reinforce_am_wagen_erst_ab_10000_schritten():
    r = S["reinforce_wagen"]
    assert r["raster"] == [1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000]
    assert [z["ab"] for z in r["16000"]] == [10000, 10000, 10000]
    assert [z["ab"] for z in r["4000"]] == [None, None, None]


def test_laufender_kritiker():
    lauf = S["laufend"]
    assert _spanne(lauf["2.0|20"]) == (20, 40)
    assert _spanne(lauf["1.0|20"]) == (40, 60)
    assert sum(x is None for x in lauf["1.0|10"]) == 1


def test_dieselben_daten_16_schritte():
    med, q90, u = _zeile("wagen", 1.0, 16, "modell")
    assert (round(med, 3), round(q90, 3), u) == (1.002, 1.009, 0)
    med, q90, u = _zeile("wagen", 1.0, 16, "kritiker")
    assert (round(med, 3), round(q90, 3), u) == (1.013, 1.105, 0.02)
    med, q90, u = _zeile("doppelwagen", 1.0, 16, "modell")
    assert (round(med, 3), round(q90, 3), u) == (1.011, 1.038, 0)
    assert _zeile("doppelwagen", 1.0, 16, "kritiker")[2] == 0.46


@pytest.mark.parametrize("sigma,s,n,pruefen", [
    (0.0, 0.5, 64, lambda z: z["nicht_schaetzbar"] == 1.0),
    (0.0, 0.5, 4000, lambda z: z["nicht_schaetzbar"] == 1.0),
    (0.03, 0.5, 64, lambda z: round(z["unbrauchbar"], 2) == 0.23),
    (0.03, 0.5, 4000, lambda z: round(z["q90"], 3) == 1.003),
    (1.0, 0.5, 64, lambda z: round(z["q90"], 3) == 1.008),
    (0.03, 3.0, 64, lambda z: round(z["unbrauchbar"], 2) == 0.04),
    (0.03, 3.0, 4000, lambda z: round(z["unbrauchbar"], 2) == 0.24)])
def test_wuerfeln(sigma, s, n, pruefen):
    assert pruefen(E.zeichnen_e2(sigma, s, n))


@pytest.mark.parametrize("u_max,richtig,beste,angelegt,befohlen", [
    (0.2, 2.72, 1.01, (2.66, 2.57, 2.65), (1.42, 1.20, 1.24)),
    (0.3, 1.05, 1.00, (1.05, 1.05, 1.05), (1.22, 1.40, 1.61)),
    (0.5, 1.00, 1.00, (1.00, 1.00, 1.00), (1.11, 1.73, 2.23)),
    (1.0, 1.00, 1.00, (1.00, 1.00, 1.00), (1.00, 1.50, 4.02))])
def test_stellgrenze(u_max, richtig, beste, angelegt, befohlen):
    g = E.e3_grenze(u_max)
    assert round(E.aus_json(g["richtig_geklemmt"]), 2) == richtig
    assert round(E.aus_json(g["beste_lineare"]), 2) == beste
    for i, sigma in enumerate((0.3, 1.0, 2.0)):
        z = E.e3_zelle(u_max, sigma)
        assert round(E.aus_json(z["angelegt"]["werte"][0]), 2) == angelegt[i]
        assert round(E.aus_json(z["befohlen"]["werte"][0]), 2) == befohlen[i]


@pytest.mark.parametrize("sigma,m16,m1000,m16000", [
    (0.1, 1.074, 1.009, 1.013), (0.3, 1.057, 1.033, 1.035), (1.0, 1.300, 1.481, 1.469), (2.0, 2.519, 3.048, 3.045)])
def test_saettigung_modell(sigma, m16, m1000, m16000):
    for n, erwartet in ((16, m16), (1000, m1000), (16000, m16000)):
        assert round(E.aus_json(E.e4_modell(True, sigma, n)["werte"][0]), 3) == erwartet


def test_saettigung_geschaetzte_wirkung_und_linearer_vergleich():
    assert round(E.e4_modell(True, 0.1, 1000)["b"], 2) == 0.89
    assert round(E.e4_modell(True, 2.0, 1000)["b"], 2) == 0.29
    assert round(E.aus_json(E.e4_modell(False, 1.0, 1000)["werte"][0]), 3) == 1.000


def test_saettigung_reinforce():
    assert round(E.aus_json(E.e4_reinforce(True, 1000)["werte"][0]), 3) == 1.018
    assert round(E.aus_json(E.e4_reinforce(True, 16000)["werte"][0]), 3) == 1.004


def test_reinforce_bei_lockerer_schwelle():
    """Für 1 000 Schritte abgestimmte Einstellung: q90 über die fünf Zufalls-Seeds zwischen 1,07 und 1,13."""
    st = E.strecke("wagen")
    q90 = [E.kennzahlen(v.kosten_verhaeltnis(st, v.reinforce(st, E.start_regel(st), [1000], np.arange(C.LAEUFE_REINFORCE), seed,
                                                              **C.REINFORCE_ABGESTIMMT["wagen"][1000])[1000]))["q90"]
           for seed in C.SEEDS_SCHWELLEN]
    assert (round(min(q90), 2), round(max(q90), 2)) == (1.07, 1.13)
    assert C.LAEUFE_REINFORCE == 32


def test_reinforce_mit_einstellung_4000_bleibt_knapp_ueber_102():
    kleinste = [min(x for x in z["q90"] if x is not None) for z in S["reinforce_wagen"]["4000"]]
    assert all(1.02 < x < 1.025 for x in kleinste)


def test_zwei_wagen_16_schritte_kritiker_bleibt_meist_bei_der_startregel():
    st = E.strecke("doppelwagen")
    K0 = E.start_regel(st)
    K = E.kritiker(st, 16, 1.0, C.SEED_MESSEN, C.LAEUFE_MODELL)[1]
    assert np.mean([np.array_equal(k, K0) for k in K]) == 0.53
    d = st.n + st.m
    assert d * (d + 1) // 2 + 1 == 22                                   # Unbekannte des Kritikers: quadratische Terme und Konstante


def test_modell_oefter_unbrauchbar_heisst_nicht_kritiker_vorn():
    """In allen Reglerstellungen, in denen nur beim Modell mehr als jeder zehnte Lauf unbrauchbar ist, liegt der Kritiker im Median hinten."""
    codes = []
    for name in C.STRECKEN:
        for sigma in C.SIGMA_STUFEN:
            for n in C.N_STUFEN:
                z = E.vergleich(name, n, sigma)
                m, k = z["modell"], z["kritiker"]
                if m["unbrauchbar"] > E.UNBRAUCHBAR_GRENZE >= k["unbrauchbar"]:
                    codes.append(E.verdict_e1(m, k)[0])
    assert codes and set(codes) == {"modell_oefter_unbrauchbar"}


def test_lauefe_und_seeds_der_messungen():
    assert (C.LAEUFE_MODELL, C.LAEUFE_REINFORCE, C.LAEUFE_GRENZE, C.SEED_MESSEN) == (100, 32, 20, 1000)
    assert (C.SIM_LAEUFE, C.SIM_T, C.E3_N) == (4000, 600, 1000)


def test_daten_ohne_regelung_genuegen():
    st = E.strecke("wagen")
    for n, erwartet in ((8, (1.003, 1.015)), (16, (1.001, 1.003))):
        K = v.modell_lqr(st, np.zeros((1, 2)), [n], np.arange(100), 1000, sigma_e=2.0)[n]
        z = E.kennzahlen(v.kosten_verhaeltnis(st, K))
        assert (round(z["median"], 3), round(z["q90"], 3), z["unbrauchbar"]) == (*erwartet, 0)
