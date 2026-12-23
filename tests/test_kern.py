"""Prüfungen der benutzten Teile des gemeinsamen Kerns (Kopien `mdl_rng`, `mdl_welt`, `mdl_verfahren`): Zufall gegen reine
Ganzzahlrechnung, Orakel gegen Handwerte, Formel gegen Simulation, Verfahren gegen Schritt-für-Schritt-Rechnung."""

import math

import numpy as np
import pytest

import mdl_rng as rng
import mdl_verfahren as v
import mdl_welt as w

WAGEN = w.wagen()
K_OPT = w.riccati(WAGEN)[1]
K0 = 0.6 * K_OPT


def _splitmix_rein(seed, i):
    maske = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & maske
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & maske
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & maske
    return z ^ (z >> 31)


def test_splitmix_gegen_reine_ganzzahlrechnung():
    assert tuple(int(x) for x in rng.splitmix_u64(0, np.arange(3))) == rng.REFERENZ_SEED0
    idx = [0, 1, 5, 1 << 40, (1 << 48) + 7]
    assert [int(x) for x in rng.splitmix_u64(1234567, np.array(idx, dtype=np.uint64))] == [_splitmix_rein(1234567, i) for i in idx]


def test_eigener_logarithmus_und_normalquantile():
    x = np.concatenate([np.linspace(1e-12, 1.0, 5001), np.array([1e-300, 0.5, 2.0, 1e10])])
    assert np.max(np.abs(rng.ln(x) - np.log(x)) / np.maximum(1.0, np.abs(np.log(x)))) < 1e-15
    for p in (1e-10, 0.001, 0.02425, 0.1, 0.5, 0.9, 0.975, 0.999, 1 - 1e-10):
        q = float(rng.normal_aus_uniform(p))
        assert 0.5 * math.erfc(-q / math.sqrt(2)) == pytest.approx(p, rel=1e-6, abs=1e-12)


def test_normalwerte_momente_und_stapelung():
    z = rng.normal(1, rng.STROM_STOERUNG, 0, np.arange(400_000))
    assert abs(z.mean()) < 0.005 and abs(z.std() - 1) < 0.005 and abs((z ** 3).mean()) < 0.02 and abs((z ** 4).mean() - 3) < 0.05
    alle = rng.normal(7, rng.STROM_START, np.arange(10), 3)
    assert np.array_equal(alle[4:6], rng.normal(7, rng.STROM_START, np.arange(4, 6), 3))


def test_skalar_ist_der_goldene_schnitt_und_wagen_wie_in_der_regelungs_reihe():
    st = w.skalar()
    P, K = w.riccati(st)
    phi = (1 + 5 ** 0.5) / 2
    assert P[0, 0] == pytest.approx(phi, abs=1e-10) and K[0, 0] == pytest.approx(1 / phi, abs=1e-10)
    assert w.kosten_optimal(st) == pytest.approx(0.25 * phi, abs=1e-10)
    assert w.riccati(w.wagen())[0][0, 0] == pytest.approx(2.94712, abs=1e-5)


@pytest.mark.parametrize("strecke", [w.skalar(), w.wagen(), w.doppelwagen()], ids=lambda s: s.name)
def test_optimum_ist_minimum_und_formel_gegen_simulation(strecke):
    _, K = w.riccati(strecke)
    K2 = K * 0.8 + 0.01
    assert w.kosten(strecke, K2) > w.kosten_optimal(strecke)
    assert np.max(np.abs(w.gradient(strecke, K))) < 1e-8
    sim = w.kosten_simuliert(strecke, lambda x: w.linear(K * 0.8, x))
    assert sim == pytest.approx(w.kosten(strecke, K * 0.8), rel=0.02)


def test_instabil_ist_unendlich():
    assert w.kosten(w.skalar(), [[0.0]]) == float("inf") and w.kosten(w.skalar(), [[2.1]]) == float("inf")


def test_episode_gegen_schritt_fuer_schritt_und_klemmen():
    st = w.wagen(u_max=0.5)
    lauf = np.array([3, 17, 40])
    X, U, E, C = w.episode(st, K0, 0.3, 7, 11, lauf, 4)
    x = w.start(st, 11, lauf, 4)
    for t in range(7):
        g = 4 * 7 + t
        u = w.linear(K0, x)
        u[:, 0] += 0.3 * rng.normal(11, rng.STROM_POLITIK, lauf, g)
        x_neu, c = w.schritt(st, x, u, 11, lauf, g)
        assert np.array_equal(U[:, t], u) and np.array_equal(C[:, t], c) and np.array_equal(X[:, t + 1], x_neu)
        assert c == pytest.approx((x ** 2).sum(1) + np.clip(u[:, 0], -0.5, 0.5) ** 2)
        x = x_neu


def test_gitter_ohne_wirksame_grenze_trifft_riccati():
    st = w.skalar(u_max=8.0)
    loes = w.dp_grenze(st, halb=(6.0,), punkte=(241,), n_u=641)
    assert loes.kosten == pytest.approx(w.kosten_optimal(w.skalar()), rel=0.02)


VERFAHREN = {
    "reinforce": lambda laeufe, b: v.reinforce(WAGEN, K0, b, laeufe, 5, sigma=0.3, alpha=0.05),
    "kritiker": lambda laeufe, b: v.kritiker_regel(WAGEN, K0, b, laeufe, 5),
    "modell": lambda laeufe, b: v.modell_lqr(WAGEN, K0, b, laeufe, 5),
}


@pytest.mark.parametrize("name", list(VERFAHREN))
def test_lauf_haengt_nicht_von_den_anderen_ab_und_budgets_sind_fortlaufend(name):
    alle = VERFAHREN[name](np.arange(4), [1600, 3200])
    einer = VERFAHREN[name](np.array([2]), [3200])
    assert alle[3200][2] == pytest.approx(einer[3200][0], rel=1e-9)
    assert not np.array_equal(alle[1600], alle[3200])


def test_kritiker_trifft_die_exakte_wertmatrix():
    L = np.arange(3)
    X, U, _, C = w.episode(WAGEN, K0, 0.5, 20_000, 2, L, 0)
    kr = v.Kritiker(3, 2, 1)
    kr.neu(np.moveaxis(X[:, :-1], 1, 0), np.moveaxis(U, 1, 0), C.T, np.moveaxis(X[:, 1:], 1, 0))
    K = np.broadcast_to(K0, (3, 1, 2))
    P = w.p_von(WAGEN, K0)
    A, B = WAGEN.A, WAGEN.B
    wahr = np.block([[WAGEN.Q + A.T @ P @ A, A.T @ P @ B], [B.T @ P @ A, WAGEN.R + B.T @ P @ B]])
    assert kr.h(K) == pytest.approx(np.broadcast_to(wahr, (3, 3, 3)), rel=0.05, abs=0.05)


@pytest.mark.parametrize("name,budget,grenze", [("reinforce", 20_000, 1.05), ("kritiker", 1_000, 1.02), ("modell", 64, 1.05)])
def test_jedes_verfahren_kommt_an(name, budget, grenze):
    z = v.kennzahlen(v.kosten_verhaeltnis(WAGEN, VERFAHREN[name](np.arange(8), [budget])[budget]))
    assert z["median"] <= grenze and z["instabil"] == 0


def test_ohne_erkundung_kein_modell_und_kennzahlen():
    aus = v.modell_lqr(WAGEN, K0, [400], np.arange(5), 5, sigma_e=0.0)
    assert v.kennzahlen(v.kosten_verhaeltnis(WAGEN, aus[400]))["instabil"] == 1.0
    assert v.kennzahlen(np.array([1.0, 1.1, 1.2, np.inf, np.nan])) == dict(median=1.2, q90=np.inf, instabil=0.4)
    werte = v.kosten_verhaeltnis(WAGEN, np.array([K_OPT, 0 * K_OPT, np.nan * K_OPT]))
    assert werte[0] == pytest.approx(1.0) and np.isinf(werte[1:]).all()
