"""Orakel mit anderem Rechenweg: Riccati gegen Wertiteration, kleinste Quadrate gegen die Normalengleichungen mit Brüchen, das Modell
ohne Störung nach n + m Schritten exakt, die Gitterregel ohne wirksame Grenze gegen die Formel, die Handbeispiele als Rechnung."""

from fractions import Fraction as F

import numpy as np
import pytest

import mdl_antrieb as a
import mdl_constants as C
import mdl_verfahren as v
import mdl_welt as w


def _riccati_wertiteration(A, B, Q, R, schritte=400):
    """P durch die Rückwärtsrechnung in anderer Form: P = Q + K'RK + (A - BK)'P(A - BK) mit K aus dem jeweiligen P."""
    P = np.zeros_like(Q)
    for _ in range(schritte):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        M = A - B @ K
        P = Q + K.T @ R @ K + M.T @ P @ M
    return P, K


@pytest.mark.parametrize("name", ["skalar", "wagen", "doppelwagen"])
def test_geschaetzte_regel_gegen_eigene_wertiteration(name):
    st = {"skalar": w.skalar, "wagen": w.wagen, "doppelwagen": w.doppelwagen}[name]()
    K0 = 0.6 * w.riccati(st)[1]
    modelle = {}
    K = v.modell_lqr(st, K0, [128], np.arange(3), 1000, sigma_e=1.0, modelle=modelle)[128]
    A, B = modelle[128]
    for i in range(3):
        _, erwartet = _riccati_wertiteration(A[i], B[i], st.Q, st.R)
        assert K[i] == pytest.approx(erwartet, rel=1e-6)


def test_kleinste_quadrate_gegen_normalengleichungen_mit_bruechen():
    """Skalar, fünf Übergänge; die Normalengleichungen [sum x x, sum x u; sum x u, sum u u][a b]' = [sum x y, sum u y] exakt gelöst."""
    daten = [(1, 0, 1), (0, 1, 3), (2, -1, 2), (1, 1, 1), (-1, 2, 0)]
    xx = sum(F(x * x) for x, u, y in daten)
    xu = sum(F(x * u) for x, u, y in daten)
    uu = sum(F(u * u) for x, u, y in daten)
    xy = sum(F(x * y) for x, u, y in daten)
    uy = sum(F(u * y) for x, u, y in daten)
    det = xx * uu - xu * xu
    a_b = (float((uu * xy - xu * uy) / det), float((xx * uy - xu * xy) / det))
    st = w.skalar()
    Z = np.array([[[x, u] for x, u, _ in daten]], dtype=float)
    Y = np.array([[[y] for _, _, y in daten]], dtype=float)
    _, A, B = a.schaetzen(st, Z, Y, len(daten))
    assert (A[0, 0, 0], B[0, 0, 0]) == pytest.approx(a_b, rel=1e-12)


@pytest.mark.parametrize("name,n_plus_m", [("skalar", 2), ("wagen", 3), ("doppelwagen", 6)])
def test_ohne_stoerung_ist_das_modell_nach_n_plus_m_schritten_exakt(name, n_plus_m):
    st = {"skalar": w.skalar, "wagen": w.wagen, "doppelwagen": w.doppelwagen}[name](s=0.0)
    K0 = 0.6 * w.riccati(st)[1]
    modelle = {}
    K = v.modell_lqr(st, K0, [n_plus_m], np.arange(4), 3, sigma_e=1.0, modelle=modelle)[n_plus_m]
    A, B = modelle[n_plus_m]
    for i in range(4):
        assert A[i] == pytest.approx(st.A, abs=1e-8) and B[i] == pytest.approx(st.B, abs=1e-8)
        assert K[i] == pytest.approx(w.riccati(st)[1], rel=1e-6)


def test_ohne_wuerfeln_nicht_bestimmbar():
    st = w.wagen()
    K = v.modell_lqr(st, 0.6 * w.riccati(st)[1], [4000], np.arange(3), 3, sigma_e=0.0)[4000]
    assert np.isnan(K).all()


def _quad(x, P):
    return float(x @ P @ x)


def test_formel_j_gegen_lange_rekursion():
    """J(K) = s^2 Spur(B' P_K B) mit P_K aus der Wertiteration der festen Regel (anderer Weg als die Lyapunov-Gleichung in mdl_welt)."""
    st = w.wagen()
    K = 0.6 * w.riccati(st)[1]
    M = st.A - st.B @ K
    P = np.zeros((2, 2))
    for _ in range(2000):
        P = st.Q + K.T @ st.R @ K + M.T @ P @ M
    assert w.kosten(st, K) == pytest.approx(st.s ** 2 * np.trace(st.B.T @ P @ st.B), rel=1e-9)
    assert _quad(np.array([1.0, 0.0]), P) > 0


def test_gitterregel_ohne_wirksame_grenze_gegen_die_formel():
    st = w.wagen(u_max=6.0)
    loes = w.dp_grenze(st, halb=(6.0, 4.0), punkte=(121, 81), n_u=81)
    sim = w.kosten_simuliert(st, lambda x: w._interpoliere(loes.achsen, loes.u, [x[:, 0], x[:, 1]])[:, None], seed=9001, laeufe=2000,
                             T=400, einlauf=100)
    ohne = w.kosten_simuliert(st, lambda x: w.linear(w.riccati(st)[1], x), seed=9001, laeufe=2000, T=400, einlauf=100)
    assert sim == pytest.approx(ohne, rel=0.03)


def test_vergleichswerte_der_gitterregel_gegen_die_formel_ohne_grenze():
    """Eine Grenze kann die besten Kosten nicht senken: J*(u_max) >= J(K*) der Formel und fällt mit wachsender Grenze. Die Werte selbst
    rechnet `tools/mdl_erzeugen.py --check --teil gitter` nach (mehrere Minuten je Wert)."""
    ohne = w.kosten_optimal(w.wagen())
    werte = [C.J_GITTER[u] for u in C.E3_UMAX]
    assert werte == sorted(werte, reverse=True)
    assert all(x >= ohne * 0.98 for x in werte)                      # 2 % Spielraum für die Simulation
    assert werte[-1] == pytest.approx(ohne, rel=0.05)                # bei der weitesten Grenze kaum noch eine Wirkung


# --- Handbeispiele ------------------------------------------------------------------------------------------------------------------------

def _riccati_skalar(a_, b_, P):
    return 1 + a_ * a_ * P - (a_ * b_ * P) ** 2 / (1 + b_ * b_ * P)


def test_handbeispiel_zwei_uebergaenge():
    daten = [(F(1), F(0), F(1)), (F(0), F(1), F(3, 2))]
    A = [[sum(z[i] * z[j] for z in daten) for j in range(2)] for i in range(2)]
    b = [sum(z[i] * z[2] for z in daten) for i in range(2)]
    det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    a_dach, b_dach = (b[0] * A[1][1] - A[0][1] * b[1]) / det, (A[0][0] * b[1] - b[0] * A[1][0]) / det
    assert (a_dach, b_dach) == (1, F(3, 2))
    P = F(4, 3)
    assert _riccati_skalar(a_dach, b_dach, P) == P
    K = a_dach * b_dach * P / (1 + b_dach ** 2 * P)
    assert K == F(1, 2)
    J = F(1, 4) * (1 + K * K) / (1 - (1 - K) ** 2)        # s = 1/2, wahre Strecke a = b = 1
    j_opt = 0.25 * (1 + 5 ** 0.5) / 2
    assert float(J) / j_opt == pytest.approx(1.030, abs=5e-4)
    st = w.skalar()
    Z = np.array([[[1, 0], [0, 1]]], dtype=float)
    _, A_, B_ = a.schaetzen(st, Z, np.array([[[1.0], [1.5]]]), 2)
    assert (A_[0, 0, 0], B_[0, 0, 0]) == pytest.approx((1.0, 1.5))
    assert 1 / w.riccati(st)[1][0, 0] == pytest.approx(1 / 0.618, rel=1e-3)


def test_handbeispiel_ohne_wuerfeln():
    """u = -x/2, Daten (1; -1/2; 1/2) und (2; -1; 1): drei Paare (a, b) passen gleich gut (Fehler 0)."""
    daten = [(F(1), F(-1, 2), F(1, 2)), (F(2), F(-1), F(1))]
    for a_, b_ in ((F(1), F(1)), (F(3, 2), F(2)), (F(1, 2), F(0))):
        assert sum((y - a_ * x - b_ * u) ** 2 for x, u, y in daten) == 0


def test_handbeispiel_stellgrenze():
    """Grenze 1, befohlen 6/5: Übergänge (0; befohlen 6/5; 1) und (1; 0; 1) ohne Störung."""
    for u, b_erwartet in ((F(6, 5), F(5, 6)), (F(1), F(1))):
        daten = [(F(0), u, F(1)), (F(1), F(0), F(1))]
        b_ = daten[0][2] / daten[0][1]           # x = 0: y = b u
        a_ = daten[1][2] / daten[1][0]           # u = 0: y = a x
        assert (a_, b_) == (1, b_erwartet)
    P = F(9, 5)
    assert _riccati_skalar(F(1), F(5, 6), P) == P
    assert F(5, 6) * P / (1 + F(25, 36) * P) == F(2, 3)
