"""Erzeugt `mdl_daten.json` (alles, was für einen Klick zu teuer ist) und prüft es mit `--check` nach.

    python tools/mdl_erzeugen.py                    # alle Teile neu rechnen und schreiben
    python tools/mdl_erzeugen.py --teil e3          # nur einen Teil neu rechnen (die anderen bleiben stehen)
    python tools/mdl_erzeugen.py --check            # alles neu rechnen und mit der Datei vergleichen (relative Toleranz 1e-6)
    python tools/mdl_erzeugen.py --check --teil e1

Teile: gitter (rechnet die Vergleichswerte J* mit Stellgrenze nach und vergleicht sie mit den Konstanten in mdl_constants, schreibt
nichts), e1 (Modell und Kritiker auf denselben Daten), reinforce, schwellen, e3 (Stellgrenze), e4 (Sättigung). In der Datei stehen J/J*
(ohne Würfeln bewertet); unendlich steht als null. Ein Rechenprozess, OMP_NUM_THREADS=1; zusammen rund eine halbe Stunde."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))

import numpy as np  # noqa: E402

import mdl_antrieb as antrieb  # noqa: E402
import mdl_constants as C  # noqa: E402
import mdl_evaluation as ev  # noqa: E402
import mdl_lspi  # noqa: E402
import mdl_verfahren as v  # noqa: E402
import mdl_welt as w  # noqa: E402

ZIEL = ORDNER / "mdl_daten.json"


def _j(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _zeile(werte) -> list:
    z = ev.kennzahlen(werte)
    return [_j(z["median"]), _j(z["q90"]), z["unbrauchbar"]]


def _log(text):
    print(text, flush=True)


def teil_e1() -> dict:
    aus = {}
    for name in C.STRECKEN:
        st = ev.strecke(name)
        K0 = ev.start_regel(st)
        aus[name] = {}
        for se in C.SIGMA_STUFEN:
            stufen = list(C.N_STUFEN)
            m = v.modell_lqr(st, K0, stufen, np.arange(C.LAEUFE_MODELL), C.SEED_MESSEN, sigma_e=se)
            k = mdl_lspi.kritiker_offline(st, K0, stufen, np.arange(C.LAEUFE_MODELL), C.SEED_MESSEN, sigma_e=se)
            aus[name][str(se)] = dict(n=stufen, modell=[_zeile(v.kosten_verhaeltnis(st, m[b])) for b in stufen],
                                      kritiker=[_zeile(v.kosten_verhaeltnis(st, k[b])) for b in stufen])
            _log(f"e1 {name} sigma_e={se}")
    return aus


def teil_reinforce() -> dict:
    aus = {}
    for name in C.STRECKEN:
        st = ev.strecke(name)
        K0 = ev.start_regel(st)
        zeilen = []
        for b in C.BUDGETS_REINFORCE:
            K = v.reinforce(st, K0, [b], np.arange(C.LAEUFE_REINFORCE), C.SEED_MESSEN, **C.REINFORCE_ABGESTIMMT[name][b])[b]
            zeilen.append(_zeile(v.kosten_verhaeltnis(st, K)))
            _log(f"reinforce {name} {b}: {zeilen[-1]}")
        aus[name] = dict(n=list(C.BUDGETS_REINFORCE), werte=zeilen)
    return aus


def _erste_stabil(raster, q90, schwelle):
    """Kleinstes n des Rasters, ab dem q90 bei allen größeren Rasterwerten <= Schwelle bleibt; None, wenn nie."""
    erste = None
    for n, q in zip(raster, q90):
        if q <= schwelle:
            erste = n if erste is None else erste
        else:
            erste = None
    return erste


def _q90(st, K):
    return ev.kennzahlen(v.kosten_verhaeltnis(st, K))["q90"]


def teil_schwellen() -> dict:
    raster = list(C.N_SCHWELLE)
    aus = {"raster": raster, "modell": {}, "kritiker": {}, "laufend": {}, "reinforce_wagen": {}}
    for name in C.STRECKEN:
        st = ev.strecke(name)
        K0 = ev.start_regel(st)
        for se in (0.3, 1.0, 2.0):
            zm, zk = [], []
            for seed in (C.SEEDS_SCHWELLEN if name == "wagen" else C.SEEDS_SCHWELLEN_ANDERE):
                m = v.modell_lqr(st, K0, raster, np.arange(C.LAEUFE_MODELL), seed, sigma_e=se)
                k = mdl_lspi.kritiker_offline(st, K0, raster, np.arange(C.LAEUFE_MODELL), seed, sigma_e=se)
                zm.append(_erste_stabil(raster, [_q90(st, m[b]) for b in raster], C.SCHWELLE))
                zk.append(_erste_stabil(raster, [_q90(st, k[b]) for b in raster], C.SCHWELLE))
            aus["modell"][f"{name}|{se}"], aus["kritiker"][f"{name}|{se}"] = zm, zk
            _log(f"schwelle {name} sigma_e={se}: modell {zm} kritiker {zk}")
    # laufender Kritiker der Reihe (mdl_verfahren.kritiker_regel), Wagen, ein Fit je `jede` Schritte; 32 Läufe
    st = ev.strecke("wagen")
    K0 = ev.start_regel(st)
    fein = [10, 20, 30, 40, 60, 64, 100, 140, 200, 300, 500, 1000]
    aus["laufend"]["raster"] = fein
    for se in (1.0, 2.0):
        for jede in (10, 20):
            zeile = []
            for seed in C.SEEDS_SCHWELLEN:
                k = v.kritiker_regel(st, K0, fein, np.arange(C.LAEUFE_REINFORCE), seed, sigma_e=se, jede=jede)
                zeile.append(_erste_stabil(fein, [_q90(st, k[b]) for b in fein], C.SCHWELLE))
            aus["laufend"][f"{se}|{jede}"] = zeile
            _log(f"laufend sigma_e={se} jede={jede}: {zeile}")
    # REINFORCE am Wagen, feines Budgetraster, mit der abgestimmten Einstellung der Budgets 4 000 und 16 000
    fein = [1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000]
    aus["reinforce_wagen"]["raster"] = fein
    for cfg_b in (4000, 16000):
        je_seed = []
        for seed in (1000, 2000, 3000):
            K = v.reinforce(st, K0, fein, np.arange(C.LAEUFE_REINFORCE), seed, **C.REINFORCE_ABGESTIMMT["wagen"][cfg_b])
            q = [_q90(st, K[b]) for b in fein]
            je_seed.append(dict(q90=[_j(x) for x in q], ab=_erste_stabil(fein, q, C.SCHWELLE)))
        aus["reinforce_wagen"][str(cfg_b)] = je_seed
        _log(f"reinforce-Raster Einstellung {cfg_b}: {[s['ab'] for s in je_seed]}")
    return aus


def teil_gitter() -> dict:
    """Die Vergleichswerte J* je Stellgrenze (Gitterregel, simuliert); der langsamste Teil (mehrere Minuten je Wert)."""
    aus = {}
    for um in C.E3_UMAX:
        t0 = time.time()
        aus[str(um)] = w.vergleichswert_grenze(w.wagen(u_max=um))
        _log(f"gitter u_max={um}: J* = {aus[str(um)]:.6f} ({time.time() - t0:.0f} s)")
    return aus


def teil_e3() -> dict:
    grenzen, zellen = {}, {}
    for um in C.E3_UMAX:
        st = w.wagen(u_max=um)
        K_opt = w.riccati(st)[1]
        K0 = ev.start_regel(st)
        j = C.J_GITTER[um]            # in mdl_constants festgehalten, vom Teil „gitter“ nachgerechnet
        lqr = float(antrieb.kosten_viele(st, K_opt[None], seed=C.SEED_SIMULATION, laeufe=C.SIM_LAEUFE, T=C.SIM_T)[0])
        K_lin, rand = antrieb.beste_lineare(st, None, K_opt[0])
        lin = float(antrieb.kosten_viele(st, K_lin[None], seed=C.SEED_SIMULATION, laeufe=C.SIM_LAEUFE, T=C.SIM_T)[0])
        grenzen[str(um)] = dict(j_gitter=j, richtig_geklemmt=_j(lqr / j), beste_lineare=_j(lin / j), K_lineare=[float(x) for x in K_lin[0]],
                                K_opt=[float(x) for x in K_opt[0]], rand_abstand=rand)
        _log(f"e3 u_max={um}: J*={j:.4f} richtig geklemmt {lqr / j:.3f} beste lineare {lin / j:.3f} K={np.round(K_lin[0], 3)}")
        for se in C.E3_SIGMA:
            zelle = {}
            for art, befohlen in (("angelegt", False), ("befohlen", True)):
                modelle = {}
                K = v.modell_lqr(st, K0, [C.E3_N], np.arange(C.LAEUFE_GRENZE), C.SEED_MESSEN, sigma_e=se, befohlen=befohlen,
                                 modelle=modelle)[C.E3_N]
                sim = antrieb.kosten_viele(st, K, seed=C.SEED_SIMULATION, laeufe=C.SIM_LAEUFE, T=C.SIM_T) / j
                A, B = modelle[C.E3_N]
                zelle[art] = dict(werte=_zeile(sim), b=float(np.nanmedian(B[:, 1, 0])),
                                  K=[float(x) for x in np.nanmedian(K[:, 0], axis=0)])
                _log(f"e3 u_max={um} sigma_e={se} {art}: {zelle[art]['werte']} b={zelle[art]['b']:.3f} K={np.round(zelle[art]['K'], 3)}")
            zellen[f"{um}|{se}"] = zelle
    return dict(grenzen=grenzen, zellen=zellen)


def _schluessel(werte):
    z = v.kennzahlen(werte)
    return (z["instabil"] > 0.2, z["median"] if np.isfinite(z["median"]) else 1e300, z["q90"] if np.isfinite(z["q90"]) else 1e300)


def _gitter_reinforce() -> list:
    """Dasselbe Gitter wie bei der Abstimmung der Reihe."""
    return [dict(sigma=s, alpha=a, schritt=art, dmax=None if art == "norm" else 0.1, T=T, E=4)
            for s in (0.1, 0.3, 1.0)
            for art, a in (("norm", 0.01), ("norm", 0.03), ("norm", 0.1), ("natur", 0.003), ("natur", 0.01), ("natur", 0.03))
            for T in (20, 50)]


def teil_e4() -> dict:
    c = C.SAETTIGUNG_C
    st = w.wagen()
    K_opt = w.riccati(st)[1]
    K0 = ev.start_regel(st)
    K_lin, rand = antrieb.beste_lineare(st, c, K_opt[0])
    beste, lqr, start = [float(x) for x in antrieb.kosten_viele(st, np.stack([K_lin, K_opt, K0]), c, seed=C.SEED_SIMULATION,
                                                             laeufe=C.SIM_LAEUFE, T=C.SIM_T)]
    aus = dict(beste=dict(j=beste, K=[float(x) for x in K_lin[0]], rand_abstand=rand, lqr_verhaeltnis=lqr / beste,
                          start_verhaeltnis=start / beste))
    _log(f"e4 beste lineare {beste:.4f} K={np.round(K_lin[0], 3)} lqr {lqr / beste:.3f} start {start / beste:.3f} rand {rand}")

    def sim(K):
        return antrieb.kosten_viele(st, K, c, seed=C.SEED_SIMULATION, laeufe=C.SIM_LAEUFE, T=C.SIM_T) / beste

    modell = {"an": {}, "aus": {}}
    for se in C.E4_SIGMA:
        budgets = list(C.E4_N)
        Z, Y = antrieb.daten(st, K0, max(budgets), np.arange(C.LAEUFE_GRENZE), C.SEED_MESSEN, se, c)
        modelle_aus = {}
        Kaus = v.modell_lqr(st, K0, budgets, np.arange(C.LAEUFE_GRENZE), C.SEED_MESSEN, sigma_e=se, modelle=modelle_aus)
        for n in budgets:
            K, A, B = antrieb.schaetzen(st, Z, Y, n)
            modell["an"][f"{se}|{n}"] = dict(werte=_zeile(sim(K)), b=float(np.nanmedian(B[:, 1, 0])),
                                             u_rms=float(np.sqrt(np.mean(Z[:, :n, st.n] ** 2))))
            modell["aus"][f"{se}|{n}"] = dict(werte=_zeile(v.kosten_verhaeltnis(st, Kaus[n])),
                                              b=float(np.nanmedian(modelle_aus[n][1][:, 1, 0])),
                                              u_rms=None)
            _log(f"e4 modell sigma_e={se} n={n}: an {modell['an'][f'{se}|{n}']['werte']} b={modell['an'][f'{se}|{n}']['b']:.3f} "
                 f"aus {modell['aus'][f'{se}|{n}']['werte']}")
    aus["modell"] = modell
    # REINFORCE auf der gesättigten Strecke neu abgestimmt (Zufalls-Seed 500, 16 Läufe), gemessen auf 1000
    budgets = list(C.E4_BUDGETS_REINFORCE)
    gitter = _gitter_reinforce()
    ergebnisse = []
    for cfg in gitter:
        K = antrieb.reinforce(st, K0, budgets, np.arange(16), C.SEED_ABSTIMMEN, c=c, **cfg)
        ergebnisse.append(np.stack([antrieb.kosten_viele(st, K[b], c, seed=C.SEED_SIMULATION, laeufe=500, T=300) / beste
                                    for b in budgets], axis=1))
    reinforce = {"an": {}, "aus": {}}
    for i, n in enumerate(budgets):
        best = min(range(len(gitter)), key=lambda g: _schluessel(ergebnisse[g][:, i]))
        cfg = gitter[best]
        K = antrieb.reinforce(st, K0, [n], np.arange(C.LAEUFE_GRENZE), C.SEED_MESSEN, c=c, **cfg)[n]
        reinforce["an"][str(n)] = dict(werte=_zeile(sim(K)), cfg=cfg)
        Ka = v.reinforce(st, K0, [n], np.arange(C.LAEUFE_GRENZE), C.SEED_MESSEN, **C.REINFORCE_ABGESTIMMT["wagen"][n])[n]
        reinforce["aus"][str(n)] = dict(werte=_zeile(v.kosten_verhaeltnis(st, Ka)), cfg=C.REINFORCE_ABGESTIMMT["wagen"][n])
        _log(f"e4 reinforce {n}: an {reinforce['an'][str(n)]['werte']} {cfg} aus {reinforce['aus'][str(n)]['werte']}")
    aus["reinforce"] = reinforce
    return aus


TEILE = dict(gitter=teil_gitter, e1=teil_e1, reinforce=teil_reinforce, schwellen=teil_schwellen, e3=teil_e3, e4=teil_e4)


def vergleichen(alt, neu, pfad="") -> list:
    """Abweichungen zwischen gespeichertem und neu gerechnetem Wert (Zahlen: relativ 1e-6)."""
    if isinstance(neu, dict):
        fehler = []
        for k in set(neu) | set(alt):
            if k not in neu or k not in alt:
                fehler.append(f"{pfad}/{k}: nur auf einer Seite")
            else:
                fehler += vergleichen(alt[k], neu[k], f"{pfad}/{k}")
        return fehler
    if isinstance(neu, list):
        if len(alt) != len(neu):
            return [f"{pfad}: Länge {len(alt)} gegen {len(neu)}"]
        return [f for i, (a, b) in enumerate(zip(alt, neu)) for f in vergleichen(a, b, f"{pfad}[{i}]")]
    if isinstance(neu, float) or isinstance(alt, float):
        if alt is None or neu is None:
            return [] if alt == neu else [f"{pfad}: {alt} gegen {neu}"]
        return [] if abs(alt - neu) <= 1e-6 * max(1.0, abs(alt)) else [f"{pfad}: {alt} gegen {neu}"]
    return [] if alt == neu else [f"{pfad}: {alt} gegen {neu}"]


def gitter_abweichungen(neu) -> list:
    """Die Vergleichswerte J* stehen in `mdl_constants.J_GITTER` auf vier Nachkommastellen."""
    return [f"gitter/{um}: {C.J_GITTER[um]} gegen {neu[str(um)]}" for um in C.E3_UMAX if abs(C.J_GITTER[um] - neu[str(um)]) > 5e-5]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teil", choices=list(TEILE), action="append")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    teile = args.teil or list(TEILE)
    alt = json.loads(ZIEL.read_text(encoding="utf-8")) if ZIEL.exists() else {}
    fehler = []
    for name in teile:
        t0 = time.time()
        neu = json.loads(json.dumps(TEILE[name]()))
        _log(f"{name} fertig ({time.time() - t0:.0f} s)")
        if name == "gitter":            # steht nicht in der JSON: geprüft werden die auf vier Stellen festgehaltenen Konstanten
            ab = gitter_abweichungen(neu)
            fehler += ab
            if not args.check:
                for f in ab:
                    _log("ABWEICHUNG " + f)
        elif args.check:
            fehler += vergleichen(alt.get(name, {}), neu, name)
        else:
            alt[name] = neu
            ZIEL.write_text(json.dumps(alt, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    if args.check:
        for f in fehler[:40]:
            _log("ABWEICHUNG " + f)
        _log(f"GESAMT: {len(teile)} Teile geprüft, {len(fehler)} Abweichungen")
        sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
