"""Kritiker auf denselben Daten: Politikiteration offline.

`mdl_verfahren.modell_lqr` sammelt Daten mit der Startregel plus Würfeln in Episoden der Länge T. Hier werden **dieselben** Daten noch einmal
gezogen (gleiche Zufallsströme) und statt eines Modells ein quadratischer Kritiker Q(x, u) angepasst (LSTD, `mdl_verfahren.Kritiker`); daraus
die gierige Regel, neuer Kritiker derselben Daten, und so fort. Es gibt keine neuen Schritte in der Umgebung."""

import numpy as np

import mdl_verfahren as v
import mdl_welt as w

ITERATIONEN = 15


def daten(strecke: w.Strecke, K0, noetig: int, laeufe, seed: int, sigma_e: float, T: int = 50):
    """(X, U angelegt, C, X') je (Läufe, noetig): die ersten `noetig` Schritte der Episoden, die auch die Modellschätzung benutzt."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    K0L = np.broadcast_to(np.asarray(K0, dtype=np.float64), (L, m, n))
    Xs, Us, Cs, Ns = [], [], [], []
    for ep in range((noetig + T - 1) // T):
        X, U, _, C = w.episode(strecke, K0L, sigma_e, T, seed, laeufe, ep)
        Xs.append(X[:, :T])
        Us.append(w.klemme(strecke, U))
        Cs.append(C)
        Ns.append(X[:, 1:])
    return tuple(np.concatenate(z, axis=1)[:, :noetig] for z in (Xs, Us, Cs, Ns))


def kritiker_offline(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, sigma_e: float, T: int = 50, iterationen: int = ITERATIONEN):
    """{budget: K (L, m, n)}. Beginnt bei K0; eine Verbesserung bleibt aus, wo der Kritiker in u nicht gekrümmt ist (H_uu nicht positiv)."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    X, U, C, Xn = daten(strecke, K0, max(budgets), laeufe, seed, sigma_e, T)
    aus = {}
    for budget in sorted(budgets):
        kr = v.Kritiker(L, n, m)
        kr.neu(*(np.moveaxis(z[:, :budget], 1, 0) for z in (X, U, C, Xn)))
        K = np.broadcast_to(np.asarray(K0, dtype=np.float64), (L, m, n)).copy()
        for _ in range(iterationen):
            H = kr.h(K)
            Huu, Hux = H[:, n:, n:], H[:, n:, :n]
            ok = np.all(np.isfinite(H), axis=(1, 2))
            ok = ok & (np.linalg.eigvalsh(np.where(ok[:, None, None], Huu, np.eye(m))).min(axis=1) > 1e-9)
            if ok.any():
                K[ok] = np.linalg.solve(Huu[ok], Hux[ok])
        aus[budget] = K
    return aus
