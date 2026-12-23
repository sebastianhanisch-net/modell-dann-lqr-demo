"""Gesättigter Antrieb: die Stellgröße u wirkt nur als u / wurzel(1 + (u/c)^2), die Kosten zählen weiterhin u.

Die Kopien `mdl_welt` und `mdl_verfahren` bleiben unverändert: dieses Modul hat seinen eigenen Übergang, seine eigene Episode, Simulation,
Datensammlung, REINFORCE-Fassung und Suche nach der besten linearen Regel. Mit `c=None` (keine Sättigung) liefert alles dieselben Werte wie
die Kopien (in den Tests geprüft). Gerechnet wird wie dort nur elementweise."""

from functools import lru_cache

import numpy as np

import mdl_rng as rng
import mdl_verfahren as v
import mdl_welt as w


def wirkung(u, c):
    """Wirksame Stellgröße; `c=None` heißt ohne Sättigung."""
    u = np.asarray(u, dtype=np.float64)
    return u if c is None else u / np.sqrt(1.0 + (u / c) ** 2)


def uebergang(strecke: w.Strecke, x, u, stoerung, c):
    """Wie `mdl_welt.uebergang`, nur wirkt `wirkung(u, c)` statt u; die Kosten zählen die (an der Grenze geklemmte) befohlene Stellgröße."""
    u = w.klemme(strecke, u)
    wirksam = wirkung(u, c)
    neu, kosten = w.uebergang(strecke, x, wirksam, stoerung)
    if c is not None:
        for i in range(strecke.m):
            for j in range(strecke.m):
                kosten = kosten + strecke.R[i, j] * (u[:, i] * u[:, j] - wirksam[:, i] * wirksam[:, j])
    return neu, kosten


def episode(strecke: w.Strecke, K, sigma, T: int, seed: int, lauf, nr: int, c):
    """Wie `mdl_welt.episode` (dieselben Würfe), mit dem eigenen Übergang."""
    lauf = np.asarray(lauf)
    L, m = len(lauf), strecke.m
    X = np.zeros((L, T + 1, strecke.n))
    U = np.zeros((L, T, m))
    C = np.zeros((L, T))
    X[:, 0] = w.start(strecke, seed, lauf, nr)
    sig = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (L,))
    z = (np.arange(nr * T, (nr + 1) * T, dtype=np.uint64)[:, None] * np.uint64(m) + np.arange(m, dtype=np.uint64)[None, :])[None]
    E = rng.normal(seed, rng.STROM_POLITIK, lauf[:, None, None], z)
    W = rng.normal(seed, rng.STROM_STOERUNG, lauf[:, None, None], z)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(T):
            mittel = w.linear(K, X[:, t])
            for j in range(m):
                U[:, t, j] = mittel[:, j] + sig * E[:, t, j]
            X[:, t + 1], C[:, t] = uebergang(strecke, X[:, t], U[:, t], W[:, t], c)
    return X, U, E, C


@lru_cache(maxsize=4)
def _wuerfe(seed: int, laeufe: int, T: int, m: int) -> np.ndarray:
    """Störungen (T, laeufe, m) der Simulation; dieselben Werte wie Schritt für Schritt in `mdl_welt.schritt`."""
    lauf = np.arange(laeufe)
    z = np.arange(T, dtype=np.uint64)[:, None, None] * np.uint64(m) + np.arange(m, dtype=np.uint64)[None, None, :]
    return rng.normal(seed, rng.STROM_STOERUNG, lauf[None, :, None], z)


def _summe_der_kosten(strecke: w.Strecke, k, c, start, wuerfe, einlauf: int) -> np.ndarray:
    """Kostensumme je Lauf nach dem Einlauf für eine Regel `k` (n Gewichte, eine Stellgröße): dieselben Rechenschritte in derselben
    Reihenfolge wie `uebergang`, nur ohne die Einträge, die null sind (deshalb um ein Vielfaches schneller)."""
    n, s, r, um = strecke.n, strecke.s, strecke.R[0, 0], strecke.u_max
    q = [(i, j, strecke.Q[i, j]) for i in range(n) for j in range(n) if strecke.Q[i, j] != 0]
    a = [[(j, strecke.A[i, j]) for j in range(n) if strecke.A[i, j] != 0] for i in range(n)]
    b = [strecke.B[i, 0] for i in range(n)]
    x = [start[:, i] for i in range(n)]
    summe = np.zeros(len(start))
    for t in range(len(wuerfe)):
        u = -(k[0] * x[0])
        for i in range(1, n):
            u -= k[i] * x[i]
        if um is not None:
            np.clip(u, -um, um, out=u)
        wirk = u if c is None else wirkung(u, c)
        if t >= einlauf:
            kosten = 0.0
            for i, j, wert in q:
                kosten = kosten + wert * x[i] * x[j]
            kosten = kosten + r * wirk * wirk
            if c is not None:
                kosten = kosten + r * (u * u - wirk * wirk)
            summe += kosten
        v_ = wirk + s * wuerfe[t][:, 0]
        neu = []
        for i in range(n):
            z = None
            for j, wert in a[i]:
                z = x[j] * wert if z is None else z + wert * x[j]
            if b[i] != 0:
                z = b[i] * v_ if z is None else z + b[i] * v_
            neu.append(np.zeros(len(start)) if z is None else z)
        x = neu
    return summe


def kosten_viele(strecke: w.Strecke, Ks, c=None, seed: int = 9001, laeufe: int = 4000, T: int = 600, einlauf: int = 100) -> np.ndarray:
    """Mittlere Kosten je Schritt nach dem Einlauf für jede Regel in `Ks` (R, 1, n), alle mit denselben Würfen wie
    `mdl_welt.kosten_simuliert` (die Störungen werden einmal gezogen). Nicht endliche Regeln und Kosten ab 1e6 je Schritt: inf; eine
    weglaufende Regel kann in der endlichen Simulation darunter bleiben und erscheint dann als sehr große Zahl."""
    assert strecke.m == 1
    Ks = np.asarray(Ks, dtype=np.float64)
    wuerfe = _wuerfe(seed, laeufe, T, strecke.m)
    start = w.start(strecke, seed, np.arange(laeufe), 0)
    werte = np.full(len(Ks), np.inf)
    with np.errstate(over="ignore", invalid="ignore"):
        for r, K in enumerate(Ks):
            if not np.all(np.isfinite(K)):
                continue
            summe = _summe_der_kosten(strecke, [float(z) for z in K[0]], c, start, wuerfe, einlauf)
            wert = float(np.mean(summe / (T - einlauf)))
            if np.isfinite(wert) and wert < 1e6:
                werte[r] = wert
    return werte


def beste_lineare(strecke: w.Strecke, c, mitte, breite: float = 0.8, runden: int = 3, punkte: int = 9, laeufe: int = 500, T: int = 300,
                  seed: int = 9001):
    """Beste lineare Regel durch Gittersuche über die n Gewichte (eine Stellgröße) mit gemeinsamen Würfen, in `runden` verfeinert.
    Rückgabe: (K (1, n), Abstand zum Gitterrand in Gitterschritten in der ersten Runde)."""
    mitte = np.array(mitte, dtype=np.float64).reshape(-1)
    best, erste_rand = (np.inf, mitte), None
    for runde in range(runden):
        achsen = [np.linspace(c_ - breite * max(abs(c_), 0.3), c_ + breite * max(abs(c_), 0.3), punkte) for c_ in mitte]
        kandidaten = np.stack(np.meshgrid(*achsen, indexing="ij"), axis=-1).reshape(-1, len(mitte))
        werte = kosten_viele(strecke, kandidaten[:, None, :], c, seed=seed, laeufe=laeufe, T=T)
        i = int(np.argmin(werte))
        if werte[i] < best[0]:
            best = (float(werte[i]), kandidaten[i].copy())
        if runde == 0:
            erste_rand = min(min(np.argmin(np.abs(a - best[1][d])), punkte - 1 - np.argmin(np.abs(a - best[1][d]))) for d, a in enumerate(achsen))
        mitte, breite = best[1], breite / 3
    return best[1][None, :], int(erste_rand)


def daten(strecke: w.Strecke, K0, noetig: int, laeufe, seed: int, sigma_e: float, c, T: int = 50):
    """(Z = [x, u] angelegt, Y = x') je (Läufe, noetig), Episoden der Länge T wie bei `mdl_verfahren.modell_lqr`."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    K0L = np.broadcast_to(np.asarray(K0, dtype=np.float64), (L, m, n))
    Zs, Ys = [], []
    for ep in range((noetig + T - 1) // T):
        X, U, _, _ = episode(strecke, K0L, sigma_e, T, seed, laeufe, ep, c)
        Zs.append(np.concatenate([X[:, :T], w.klemme(strecke, U)], axis=2))
        Ys.append(X[:, 1:])
    return np.concatenate(Zs, axis=1)[:, :noetig], np.concatenate(Ys, axis=1)[:, :noetig]


def schaetzen(strecke: w.Strecke, Z, Y, budget: int):
    """Kleinste Quadrate [A B] aus den ersten `budget` Übergängen je Lauf und Riccati: (K, A, B), nan wo nicht schätzbar. Dieselben
    Schritte wie `mdl_verfahren.modell_lqr`."""
    L, n, m = len(Z), strecke.n, strecke.m
    K = np.full((L, m, n), np.nan)
    Ad, Bd = np.full((L, n, n), np.nan), np.full((L, n, m), np.nan)
    for i in range(L):
        theta, _, rang, _ = np.linalg.lstsq(Z[i, :budget], Y[i, :budget], rcond=1e-9)
        if rang < n + m or not np.all(np.isfinite(theta)):
            continue
        Ad[i], Bd[i] = theta.T[:, :n], theta.T[:, n:]
        try:
            dach = w.Strecke("dach", Ad[i], Bd[i], strecke.Q, strecke.R, strecke.s)
            K[i] = w.riccati(dach, schritte=3000, tol=1e-11)[1]
        except (RuntimeError, np.linalg.LinAlgError):
            pass
    return K, Ad, Bd


def reinforce(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, c, sigma: float, alpha: float, T: int = 20, E: int = 4,
              schritt: str = "norm", dmax=None):
    """`mdl_verfahren.reinforce` (Restkosten, Basislinie aus demselben Stapel per kleinste Quadrate) auf der Strecke mit Sättigung."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    K = np.broadcast_to(np.asarray(K0, dtype=np.float64), (L, m, n)).copy()
    sig = float(np.exp(np.log(sigma)))          # wie in der Kopie (dort wird log sigma geführt)
    ids = v.welt_ids(laeufe, E)
    je = T * E
    rest = np.arange(T, 0, -1, dtype=np.float64)
    aus, it = {}, 0
    for budget in sorted(budgets):
        while (it + 1) * je <= budget:
            X, U, Eps, C = episode(strecke, np.repeat(K, E, axis=0), np.full(L * E, sig), T, seed, ids, it, c)
            X = np.nan_to_num(np.clip(X, -1e6, 1e6))[:, :T].reshape(L, E, T, n)
            C = np.nan_to_num(np.minimum(C, 1e12), nan=1e12).reshape(L, E, T)
            eps = Eps.reshape(L, E, T, m)
            G = np.cumsum(C[:, :, ::-1], axis=2)[:, :, ::-1]
            anteil = np.broadcast_to(rest[None, None, :, None] / T, (L, E, T, 1))
            F = np.concatenate([np.ones((L, E, T, 1)), anteil, v._quad(X), v._quad(X) * anteil], axis=3).reshape(L, E * T, -1)
            sk = np.sqrt((F ** 2).mean(axis=1)) + 1e-12
            Fs = F / sk[:, None, :]
            M = Fs.transpose(0, 2, 1) @ Fs + 1e-6 * E * T * np.eye(F.shape[2])
            koef = np.linalg.solve(M, Fs.transpose(0, 2, 1) @ G.reshape(L, E * T, 1))
            A = G - (Fs @ koef).reshape(L, E, T)
            g = np.nan_to_num(-np.einsum("letm,letn,let->lmn", eps, X, A) / sig / (E * T))
            if schritt == "norm":
                delta = -alpha * g / (np.sqrt((g ** 2).sum(axis=(1, 2)))[:, None, None] + 1e-12)
            else:
                if schritt == "natur":
                    S = np.einsum("letn,letk->lnk", X, X) / (E * T) + 1e-6 * np.eye(n)
                    g = np.linalg.solve(S, g.transpose(0, 2, 1)).transpose(0, 2, 1) * sig ** 2
                else:
                    assert schritt == "fest"
                delta = -alpha * g
                if dmax is not None:
                    laenge = np.sqrt((delta ** 2).sum(axis=(1, 2)))
                    delta = delta * np.minimum(1.0, dmax / np.maximum(laenge, 1e-12))[:, None, None]
            K = np.clip(K + np.nan_to_num(delta), -20, 20)
            it += 1
        aus[budget] = K.copy()
    return aus
