"""Die vorgerechnete Datei passt zum Code: Aufbau und Stichproben, je Teil neu gerechnet (alles prüft tools/mdl_erzeugen.py --check)."""

import numpy as np
import pytest

import mdl_antrieb
import mdl_constants as C
import mdl_evaluation as E
import mdl_verfahren as v
import mdl_welt as w


def _gleich(gespeichert, werte, rel=1e-6):
    z = E.kennzahlen(werte)
    s = E.werte_json(gespeichert)
    for k in ("median", "q90", "unbrauchbar"):
        if np.isinf(z[k]) or np.isinf(s[k]):
            assert z[k] == s[k], k
        else:
            assert z[k] == pytest.approx(s[k], rel=rel), k


def test_alle_teile_und_alle_zellen_vorhanden():
    d = E.daten()
    assert set(d) == {"e1", "reinforce", "schwellen", "e3", "e4"}
    for name in C.STRECKEN:
        for s_e in C.SIGMA_STUFEN:
            k = E.e1_kurven(name, s_e)
            assert k["n"] == list(C.N_STUFEN) and len(k["modell"]) == len(k["kritiker"]) == len(C.N_STUFEN)
        assert E.e1_reinforce(name)["n"] == list(C.BUDGETS_REINFORCE)
    assert set(d["e3"]["zellen"]) == {f"{u}|{s}" for u in C.E3_UMAX for s in C.E3_SIGMA}
    assert set(d["e4"]["modell"]["an"]) == {f"{s}|{n}" for s in C.E4_SIGMA for n in C.E4_N}
    for u in C.E3_UMAX:
        assert E.e3_grenze(u)["j_gitter"] == pytest.approx(C.J_GITTER[u], abs=1e-3)
        assert E.e3_grenze(u)["rand_abstand"] >= 1                      # beste lineare Regel nicht am Rand des Suchgitters
    assert d["e4"]["beste"]["rand_abstand"] >= 1


@pytest.mark.parametrize("name,sigma,n", [("skalar", 1.0, 12), ("wagen", 2.0, 8), ("wagen", 0.3, 4000), ("doppelwagen", 1.0, 32)])
def test_e1_kurven_gleich_neu_gerechnet(name, sigma, n):
    st = E.strecke(name)
    i = C.N_STUFEN.index(n)
    _gleich(E.daten()["e1"][name][str(sigma)]["modell"][i], E.modell(st, n, sigma, C.SEED_MESSEN, C.LAEUFE_MODELL)[0])
    _gleich(E.daten()["e1"][name][str(sigma)]["kritiker"][i], E.kritiker(st, n, sigma, C.SEED_MESSEN, C.LAEUFE_MODELL)[0])


def test_schwellen_eines_zufalls_seeds_gleich_neu_gerechnet():
    """Kernzahlen am Wagen, sigma 2, erster Zufalls-Seed: ab welcher Schrittzahl bleibt das q90 höchstens bei der Schwelle?"""
    st = E.strecke("wagen")
    d = E.daten()["schwellen"]
    for art, rechnen in (("modell", lambda n: E.modell(st, n, 2.0, C.SEEDS_SCHWELLEN[0], C.LAEUFE_MODELL)[0]),
                         ("kritiker", lambda n: E.kritiker(st, n, 2.0, C.SEEDS_SCHWELLEN[0], C.LAEUFE_MODELL)[0])):
        ab = d[art]["wagen|2.0"][0]
        davor = C.N_SCHWELLE[C.N_SCHWELLE.index(ab) - 1]
        assert E.kennzahlen(rechnen(davor))["q90"] > C.SCHWELLE, art                        # eine Stufe weniger reicht nicht
        assert all(E.kennzahlen(rechnen(n))["q90"] <= C.SCHWELLE for n in C.N_SCHWELLE if n >= ab), art


def test_reinforce_gleich_neu_gerechnet():
    st = E.strecke("wagen")
    K = v.reinforce(st, E.start_regel(st), [1000], np.arange(C.LAEUFE_REINFORCE), C.SEED_MESSEN, **C.REINFORCE_ABGESTIMMT["wagen"][1000])[1000]
    i = C.BUDGETS_REINFORCE.index(1000)
    _gleich(E.daten()["reinforce"]["wagen"]["werte"][i], v.kosten_verhaeltnis(st, K))


def test_e3_zelle_gleich_neu_gerechnet():
    um, se = 0.5, 1.0
    st = w.wagen(u_max=um)
    K = v.modell_lqr(st, E.start_regel(st), [C.E3_N], np.arange(C.LAEUFE_GRENZE), C.SEED_MESSEN, sigma_e=se, befohlen=True)[C.E3_N]
    werte = mdl_antrieb.kosten_viele(st, K, seed=C.SEED_SIMULATION, laeufe=C.SIM_LAEUFE, T=C.SIM_T) / E.e3_grenze(um)["j_gitter"]
    _gleich(E.e3_zelle(um, se)["befohlen"]["werte"], werte, rel=1e-2)   # kleinste Quadrate an der Grenze: je nach Rechner in der 3. Stelle anders


def test_e4_zelle_und_beste_regel_gleich_neu_gerechnet():
    st = w.wagen()
    c = C.SAETTIGUNG_C
    beste = E.daten()["e4"]["beste"]
    j = mdl_antrieb.kosten_viele(st, np.array([[beste["K"]]]), c, seed=C.SEED_SIMULATION, laeufe=C.SIM_LAEUFE, T=C.SIM_T)[0]
    assert j == pytest.approx(beste["j"], rel=1e-6)
    Z, Y = mdl_antrieb.daten(st, E.start_regel(st), 1000, np.arange(C.LAEUFE_GRENZE), C.SEED_MESSEN, 0.3, c)
    K, _, B = mdl_antrieb.schaetzen(st, Z, Y, 1000)
    zelle = E.e4_modell(True, 0.3, 1000)
    assert float(np.nanmedian(B[:, 1, 0])) == pytest.approx(zelle["b"], rel=1e-6)
    _gleich(zelle["werte"], mdl_antrieb.kosten_viele(st, K, c, seed=C.SEED_SIMULATION, laeufe=C.SIM_LAEUFE, T=C.SIM_T) / beste["j"])


def test_e4_reinforce_einstellung_ist_im_gitter_und_ohne_saettigung_die_abgestimmte():
    for n in C.E4_BUDGETS_REINFORCE:
        an = E.e4_reinforce(True, n)["cfg"]
        assert an["sigma"] in (0.1, 0.3, 1.0) and an["T"] in (20, 50) and an["E"] == 4
        assert E.e4_reinforce(False, n)["cfg"] == C.REINFORCE_ABGESTIMMT["wagen"][n]
