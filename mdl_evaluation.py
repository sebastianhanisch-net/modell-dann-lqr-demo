"""Rechnungen der Seite und die Verdikte (reine Funktionen).

Maß: J/J* = mittlere Kosten je Schritt der gelernten Regel ohne Würfeln durch die der besten Regel; „unbrauchbar“ heißt instabil oder gar
nicht schätzbar (zählt nie als große Zahl in ein Mittel)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import mdl_antrieb as antrieb
import mdl_constants as C
import mdl_lspi
import mdl_verfahren as v
import mdl_welt as w

DATEI = Path(__file__).resolve().parent / "mdl_daten.json"


@lru_cache(maxsize=None)
def daten() -> dict:
    """Vorgerechnete Messungen (Erzeuger: tools/mdl_erzeugen.py)."""
    return json.loads(DATEI.read_text(encoding="utf-8"))


def strecke(name: str, s: float | None = None, u_max: float | None = None) -> w.Strecke:
    bauer = {"skalar": w.skalar, "wagen": w.wagen, "doppelwagen": w.doppelwagen}[name]
    kw = {} if s is None else {"s": s}
    return bauer(u_max=u_max, **kw)


def start_regel(st: w.Strecke) -> np.ndarray:
    return C.STARTFAKTOR * w.riccati(st)[1]


def kennzahlen(werte) -> dict:
    """median, q90 (nächsthöherer Wert), Anteil unbrauchbar; median/q90 sind inf, wenn zu viele Läufe unbrauchbar sind."""
    z = v.kennzahlen(np.asarray(werte, dtype=np.float64))
    return dict(median=z["median"], q90=z["q90"], unbrauchbar=z["instabil"])


def modell(st: w.Strecke, n: int, sigma_e: float, seed: int, laeufe: int, befohlen: bool = False):
    """(J/J* je Lauf, A, B geschätzt, K)."""
    modelle = {}
    K = v.modell_lqr(st, start_regel(st), [n], np.arange(laeufe), seed, sigma_e=sigma_e, befohlen=befohlen, modelle=modelle)[n]
    return v.kosten_verhaeltnis(st, K), modelle[n][0], modelle[n][1], K


def kritiker(st: w.Strecke, n: int, sigma_e: float, seed: int, laeufe: int):
    """(J/J* je Lauf, K) des Kritikers auf denselben Daten."""
    K = mdl_lspi.kritiker_offline(st, start_regel(st), [n], np.arange(laeufe), seed, sigma_e=sigma_e)[n]
    return v.kosten_verhaeltnis(st, K), K


BEISPIEL_BIS = 1000         # das wachsende Beispiel zeigt mindestens so viele Schritte, mehr nur, wenn der Regler mehr verlangt


def beispiel(name: str, n: int, sigma_e: float, seed: int) -> dict:
    """Ein einzelner Lauf (Lauf 0 des Zufalls-Seeds): Schätzung, Regel und Kosten nach n Schritten, dazu alle Stufen bis
    max(n, BEISPIEL_BIS)."""
    st = strecke(name)
    modelle = {}
    budgets = sorted({b for b in C.N_STUFEN if b <= max(n, BEISPIEL_BIS)} | {n})
    K = v.modell_lqr(st, start_regel(st), budgets, np.arange(1), seed, sigma_e=sigma_e, modelle=modelle)
    Kk = mdl_lspi.kritiker_offline(st, start_regel(st), budgets, np.arange(1), seed, sigma_e=sigma_e)
    kurve_m = [float(v.kosten_verhaeltnis(st, K[b])[0]) for b in budgets]
    kurve_k = [float(v.kosten_verhaeltnis(st, Kk[b])[0]) for b in budgets]
    A, B = modelle[n]
    _, K_opt = w.riccati(st)
    return dict(n=budgets, modell=kurve_m, kritiker=kurve_k, A=A[0], B=B[0], K=K[n][0], K_opt=K_opt,
                j=kurve_m[budgets.index(n)], jk=kurve_k[budgets.index(n)], start=float(v.kosten_verhaeltnis(st, start_regel(st)[None])[0]))


def vergleich(name: str, n: int, sigma_e: float) -> dict:
    """E1: Modell und Kritiker auf denselben Daten, je `LAEUFE_MODELL` Läufe (Zufalls-Seed 1000), vorgerechnet (mdl_daten.json)."""
    kurven = e1_kurven(name, sigma_e)
    i = kurven["n"].index(n)
    return dict(modell=kurven["modell"][i], kritiker=kurven["kritiker"][i])


def zeichnen_e2(sigma_e: float, s: float, n: int) -> dict:
    """E2: die skalare Strecke, 100 Läufe: geschätzte (a, b) und J/J*."""
    st = strecke("skalar", s=s)
    werte, A, B, _ = modell(st, n, sigma_e, C.SEED_MESSEN, C.LAEUFE_MODELL)
    a, b = A[:, 0, 0], B[:, 0, 0]
    z = kennzahlen(werte)
    z.update(a=a, b=b, nicht_schaetzbar=float(np.mean(~np.isfinite(a))))
    return z


# --- Verdikte (reine Funktionen) -----------------------------------------------------------------------------------------------------------

UNBRAUCHBAR_GRENZE = 0.10
GLEICH_Q90 = 1.001
GUT_Q90 = 1.02


def _zahl(x: float, stellen: int = 3) -> str:
    """Deutsche Zahl für Verdikte; unendlich heißt unbrauchbar."""
    if not np.isfinite(x):
        return "unbrauchbar"
    return f"{x:.{stellen}f}".replace(".", ",")


def _prozent(x: float) -> str:
    return f"{round(100 * x):d} %"


def verdict_e1(m: dict, k: dict) -> tuple[str, str, str]:
    """Modell gegen Kritiker auf denselben Daten. (Code, Art, Text)."""
    um, uk = m["unbrauchbar"], k["unbrauchbar"]
    zahlen = (f"q90 von J/J*: Modell {_zahl(m['q90'])}, Kritiker {_zahl(k['q90'])}; unbrauchbar: Modell {_prozent(um)}, "
              f"Kritiker {_prozent(uk)}.")
    if um > UNBRAUCHBAR_GRENZE and uk > UNBRAUCHBAR_GRENZE:
        return "zu_wenig", "warning", f"**Zu wenig Daten** für beide: mehr als jeder zehnte Lauf ist unbrauchbar. {zahlen}"
    if uk > UNBRAUCHBAR_GRENZE:
        return "modell_vorn", "success", f"**Das Modell liegt vorn:** beim Kritiker ist mehr als jeder zehnte Lauf unbrauchbar. {zahlen}"
    if um > UNBRAUCHBAR_GRENZE and k["median"] > m["median"]:
        return ("modell_oefter_unbrauchbar", "warning",
                f"**Kein klarer Sieger:** beim Modell ist mehr als jeder zehnte Lauf unbrauchbar, im Median liegt es aber vor dem Kritiker "
                f"({_zahl(m['median'])} gegen {_zahl(k['median'])}). Kann der Kritiker die Regel nicht verbessern, bleibt die Startregel; "
                f"das zählt nicht als unbrauchbar. {zahlen}")
    if um > UNBRAUCHBAR_GRENZE:
        return "kritiker_vorn", "warning", f"**Der Kritiker liegt vorn:** beim Modell ist mehr als jeder zehnte Lauf unbrauchbar. {zahlen}"
    if m["q90"] <= GLEICH_Q90 and k["q90"] <= GLEICH_Q90:
        return "gleich", "info", f"**Kein sichtbarer Unterschied:** beide liegen in 90 % der Läufe höchstens 0,1 % über dem Optimum. {zahlen}"
    if (k["q90"] - 1) >= 2 * (m["q90"] - 1):
        return "modell_vorn", "success", f"**Das Modell liegt vorn:** sein q90 ist höchstens halb so weit vom Optimum entfernt. {zahlen}"
    if (m["q90"] - 1) >= 2 * (k["q90"] - 1):
        return "kritiker_vorn", "warning", f"**Der Kritiker liegt vorn:** sein q90 ist höchstens halb so weit vom Optimum entfernt. {zahlen}"
    return "nah", "info", f"**Nah beieinander:** keiner der beiden ist doppelt so nah am Optimum wie der andere. {zahlen}"


def verdict_e2(z: dict) -> tuple[str, str, str]:
    """Was leistet das Würfeln? z: kennzahlen + nicht_schaetzbar."""
    text = (f"Median J/J* {_zahl(z['median'])}, q90 {_zahl(z['q90'])}, unbrauchbar {_prozent(z['unbrauchbar'])}, davon nicht schätzbar "
            f"{_prozent(z['nicht_schaetzbar'])}.")
    if z["nicht_schaetzbar"] > 0.5:
        return "nicht_bestimmbar", "error", f"**a und b sind nicht bestimmbar:** die Daten passen zu vielen Paaren gleich gut. {text}"
    if z["unbrauchbar"] > UNBRAUCHBAR_GRENZE:
        return "oft_instabil", "error", f"**Oft unbrauchbar:** mehr als jeder zehnte Lauf ist instabil oder nicht schätzbar. {text}"
    if z["q90"] <= GUT_Q90:
        return "gut", "success", f"**Gut:** 90 % der Läufe liegen höchstens 2 % über dem Optimum. {text}"
    return "ungenau", "warning", f"**Ungenau:** brauchbar, aber in mehr als 10 % der Läufe mehr als 2 % über dem Optimum. {text}"


def verdict_e3(angelegt: float, befohlen: float, richtig_geklemmt: float, wahl_befohlen: bool) -> tuple[str, str, str]:
    """Stellgrenze: Mediane von J/J* gegen die Gitterregel, dazu die Riccati-Regel des richtigen Modells, an der Grenze geklemmt."""
    text = (f"Median: mit angelegtem u {_zahl(angelegt)}, mit befohlenem u {_zahl(befohlen)}; die Regel des richtigen Modells, "
            f"geklemmt, {_zahl(richtig_geklemmt)}.")
    toleranz = 0.02
    if wahl_befohlen:
        if befohlen > angelegt + toleranz:
            return "b_zu_klein", "error", f"**Befohlen statt angelegt schadet:** B wird zu klein geschätzt, die Regel zu kräftig. {text}"
        if befohlen < angelegt - toleranz:
            return "fehler_hilft", "warning", f"**Der Fehler hilft hier zufällig:** die falsche Schätzung liegt näher am Optimum. {text}"
        return "egal", "info", f"**Egal:** befohlen oder angelegt ändert den Median um höchstens 0,02. {text}"
    if richtig_geklemmt > 1 + toleranz:
        return ("richtiges_modell_verliert", "warning",
                f"**Auch das richtige Modell verliert:** die ausgerechnete Regel weiß von der Grenze nichts. {text}")
    if befohlen > angelegt + toleranz:
        return "angelegt_richtig", "success", f"**Mit angelegtem u geht es gut,** mit befohlenem u läge der Median höher. {text}"
    if befohlen < angelegt - toleranz:
        return "befohlen_naeher", "warning", f"**Hier läge befohlenes u näher am Optimum,** obwohl es die falsche Schätzung ist. {text}"
    return "egal", "info", f"**Egal:** befohlen oder angelegt ändert den Median um höchstens 0,02. {text}"


def verdict_e4(saettigt: bool, median: float, median_gross: float, reinforce_gross: float, q90: float) -> tuple[str, str, str]:
    """Sättigung. median/q90: Modell bei den gewählten Daten; median_gross: Modell bei 16 000 Schritten (selbes Würfeln);
    reinforce_gross: REINFORCE bei 16 000 Schritten."""
    text = (f"Modell: Median {_zahl(median)}, q90 {_zahl(q90)}; mit 16 000 Schritten Median {_zahl(median_gross)}; REINFORCE nach "
            f"16 000 Schritten Median {_zahl(reinforce_gross)}.")
    if not saettigt:
        if q90 <= GUT_Q90:
            return "passt", "success", f"**Das Modell passt** (linearer Antrieb). {text}"
        return "zu_wenig_daten", "warning", f"**Das Modell passt, die Daten reichen noch nicht.** {text}"
    if median <= GUT_Q90:
        return "passt_hier", "info", f"**Hier noch gut:** der Median liegt höchstens 2 % über der besten linearen Regel. {text}"
    if median_gross > GUT_Q90 and reinforce_gross < median_gross:
        return ("direkt_besser", "error",
                f"**Auch mit viel Daten schlechter als direktes Lernen** (16 000 Schritte): die lineare Modellklasse passt nicht zum "
                f"Antrieb. {text}")
    return "mehr_daten", "warning", f"**Mehr Daten helfen noch:** bei 16 000 Schritten ist das Modell näher an der besten linearen Regel. {text}"


# --- Vorgerechnetes lesen --------------------------------------------------------------------------------------------------------------------

def aus_json(x) -> float:
    return float("inf") if x is None else float(x)


def werte_json(zeile) -> dict:
    """[median, q90, unbrauchbar] -> dict."""
    return dict(median=aus_json(zeile[0]), q90=aus_json(zeile[1]), unbrauchbar=float(zeile[2]))


def e1_kurven(name: str, sigma_e: float) -> dict:
    d = daten()["e1"][name][str(sigma_e)]
    return dict(n=d["n"], modell=[werte_json(z) for z in d["modell"]], kritiker=[werte_json(z) for z in d["kritiker"]])


def e1_reinforce(name: str) -> dict:
    d = daten()["reinforce"][name]
    return dict(n=d["n"], werte=[werte_json(z) for z in d["werte"]])


def e3_zelle(u_max: float, sigma_e: float) -> dict:
    return daten()["e3"]["zellen"][f"{u_max}|{sigma_e}"]


def e3_grenze(u_max: float) -> dict:
    return daten()["e3"]["grenzen"][str(u_max)]


def e4_modell(saettigt: bool, sigma_e: float, n: int) -> dict:
    return daten()["e4"]["modell"]["an" if saettigt else "aus"][f"{sigma_e}|{n}"]


def e4_reinforce(saettigt: bool, n: int) -> dict:
    return daten()["e4"]["reinforce"]["an" if saettigt else "aus"][str(n)]
