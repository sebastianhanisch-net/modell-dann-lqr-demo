"""Die eigenen Module: Kritiker auf denselben Daten und gesättigter Antrieb. Jede Fassung gegen die Kopie oder gegen eine einfache
Schleife."""

import numpy as np
import pytest

import mdl_antrieb as a
import mdl_constants as C
import mdl_evaluation as E
import mdl_lspi
import mdl_rng as rng
import mdl_verfahren as v
import mdl_welt as w

WAGEN = w.wagen()
K0 = 0.6 * w.riccati(WAGEN)[1]
L = np.arange(5)


@pytest.mark.parametrize("n", [16, 64, 130])
def test_dieselben_daten_wie_bei_der_modellschaetzung(n):
    """Aus denselben Daten, die `mdl_lspi` sieht, folgt bitgleich die Regel der Kopie `modell_lqr`."""
    X, U, C_, Xn = mdl_lspi.daten(WAGEN, K0, n, L, 1000, 1.0)
    Z = np.concatenate([X, U], axis=2)
    K, _, _ = a.schaetzen(WAGEN, Z, Xn, n)
    assert np.array_equal(K, v.modell_lqr(WAGEN, K0, [n], L, 1000, sigma_e=1.0)[n])
    Za, Ya = a.daten(WAGEN, K0, n, L, 1000, 1.0, None)
    assert np.array_equal(Z, Za) and np.array_equal(Xn, Ya)


def test_kritiker_offline_ohne_stoerung_trifft_die_beste_regel():
    st = w.wagen(s=0.0)
    K = mdl_lspi.kritiker_offline(st, K0, [60], np.arange(3), 4, sigma_e=1.0)[60]
    assert K == pytest.approx(np.broadcast_to(w.riccati(st)[1], (3, 1, 2)), rel=1e-6)


def test_kritiker_offline_haengt_nicht_von_den_anderen_laeufen_ab():
    alle = mdl_lspi.kritiker_offline(WAGEN, K0, [64], np.arange(4), 9, sigma_e=1.0)[64]
    einer = mdl_lspi.kritiker_offline(WAGEN, K0, [64], np.array([2]), 9, sigma_e=1.0)[64]
    assert alle[2] == pytest.approx(einer[0], rel=1e-9)


def test_wirkung_gegen_handwerte():
    u = np.array([0.0, 1.0, 3.0, -1.0])
    assert a.wirkung(u, 1.0) == pytest.approx([0.0, 1 / 2 ** 0.5, 3 / 10 ** 0.5, -1 / 2 ** 0.5])
    assert np.array_equal(a.wirkung(u, None), u)


def test_uebergang_mit_saettigung_gegen_skalare_rechnung():
    st = w.wagen()
    x = np.array([[1.0, -2.0]])
    u = np.array([[3.0]])
    stoerung = np.array([[0.5]])
    neu, kosten = a.uebergang(st, x, u, stoerung, 1.0)
    wirk = 3 / 10 ** 0.5
    assert neu[0] == pytest.approx([1.0 + (-2.0), -2.0 + wirk + 0.2 * 0.5])
    assert kosten[0] == pytest.approx(1.0 + 4.0 + 9.0)          # die Kosten zählen den Befehl u = 3, nicht die Wirkung


@pytest.mark.parametrize("c", [None, 1.0])
def test_episode_mit_saettigung_gegen_schritt_fuer_schritt(c):
    lauf = np.array([1, 8])
    X, U, _, C_ = a.episode(WAGEN, K0, 0.7, 6, 3, lauf, 2, c)
    x = w.start(WAGEN, 3, lauf, 2)
    for t in range(6):
        g = 2 * 6 + t
        u = w.linear(K0, x)
        u[:, 0] += 0.7 * rng.normal(3, rng.STROM_POLITIK, lauf, g)
        wirk = u if c is None else u / np.sqrt(1 + (u / c) ** 2)
        xn = np.stack([x[:, 0] + x[:, 1], x[:, 1] + wirk[:, 0] + 0.2 * rng.normal(3, rng.STROM_STOERUNG, lauf, g)], axis=1)
        assert U[:, t] == pytest.approx(u) and X[:, t + 1] == pytest.approx(xn) and C_[:, t] == pytest.approx((x ** 2).sum(1) + u[:, 0] ** 2)
        x = xn
    if c is None:
        X2, U2, _, C2 = w.episode(WAGEN, K0, 0.7, 6, 3, lauf, 2)
        assert np.array_equal(X, X2) and np.array_equal(U, U2) and np.array_equal(C_, C2)


def test_simulation_vieler_regeln_wie_die_einzelne_in_der_kopie():
    Ks = np.stack([K0, 1.2 * K0, np.full_like(K0, np.nan), 0 * K0])
    werte = a.kosten_viele(WAGEN, Ks, laeufe=200, T=150, einlauf=50)
    for K, wert in zip(Ks[:2], werte[:2]):
        assert wert == w.kosten_simuliert(WAGEN, lambda x, K=K: w.linear(K, x), laeufe=200, T=150, einlauf=50)
    assert np.isinf(werte[2])                                           # nicht endliche Regel
    assert werte[3] > 100 * werte[0]                                    # ohne Regelung läuft der Wagen weg, in endlicher Zeit bleibt das endlich


@pytest.mark.parametrize("cfg", [C.REINFORCE_ABGESTIMMT["wagen"][1000], C.REINFORCE_ABGESTIMMT["skalar"][4000],
                                 C.REINFORCE_ABGESTIMMT["wagen"][16000]], ids=["natur", "norm", "natur-T50"])
def test_reinforce_ohne_saettigung_ist_die_kopie(cfg):
    assert np.array_equal(v.reinforce(WAGEN, K0, [1600], np.arange(3), 7, **cfg)[1600],
                          a.reinforce(WAGEN, K0, [1600], np.arange(3), 7, c=None, **cfg)[1600])


def test_saettigung_aendert_das_modell_und_das_lernen():
    Z, Y = a.daten(WAGEN, K0, 200, L, 1000, 1.0, 1.0)
    _, _, B = a.schaetzen(WAGEN, Z, Y, 200)
    assert np.all(B[:, 1, 0] < 0.9)                                     # wirksam ist weniger als befohlen
    cfg = C.REINFORCE_ABGESTIMMT["wagen"][1000]
    assert not np.array_equal(a.reinforce(WAGEN, K0, [800], L, 7, c=1.0, **cfg)[800],
                              a.reinforce(WAGEN, K0, [800], L, 7, c=None, **cfg)[800])


def test_beste_lineare_ohne_saettigung_liegt_bei_riccati():
    K_opt = w.riccati(WAGEN)[1]
    K, rand = a.beste_lineare(WAGEN, None, K_opt[0], laeufe=500, T=300)
    assert rand >= 1                                                      # nicht am Rand des ersten Gitters
    assert w.kosten(WAGEN, K) / w.kosten_optimal(WAGEN) < 1.01


def test_beispiel_waechst_und_passt_zum_einzelnen_lauf():
    b = E.beispiel("wagen", 16, 2.0, 0)
    assert b["n"] == [x for x in C.N_STUFEN if x <= 1000] and len(b["modell"]) == len(b["n"])
    einzel = v.modell_lqr(E.strecke("wagen"), E.start_regel(E.strecke("wagen")), [16], np.arange(1), 0, sigma_e=2.0)[16]
    assert b["K"] == pytest.approx(einzel[0]) and b["j"] == pytest.approx(v.kosten_verhaeltnis(WAGEN, einzel)[0])
