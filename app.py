"""Modell schätzen, dann rechnen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Wer weiß, dass die Strecke linear ist, schätzt A und B aus Daten und rechnet die für dieses Modell beste Regel aus. Die Demo vergleicht das
mit einem Kritiker auf denselben Daten und mit REINFORCE und zeigt, wann die Rechnung nicht mehr stimmt.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np

import mdl_constants as C
import mdl_evaluation as E
from mdl_layout import dunkles_design, kopf_css
from mdl_pdf_export import bericht
from mdl_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from mdl_visualization import build_antrieb, build_beispiel, build_grenze, build_punktwolke, build_vergleich

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Modell schätzen, dann rechnen – Sebastian Hanisch", layout="wide")


def zahl(x: float, stellen: int = 3) -> str:
    """Deutsche Zahl; unendlich heißt unbrauchbar, nan nicht schätzbar."""
    if x != x:
        return "nicht schätzbar"
    if not np.isfinite(x):
        return "unbrauchbar"
    return f"{x:.{stellen}f}".replace(".", ",")


def matrix(M) -> str:
    """Zahlen einer Matrix für eine Tabellenzelle."""
    return " ; ".join(" ".join(zahl(float(w), 2) for w in zeile) for zeile in np.atleast_2d(M))


def schritte_text(n) -> str:
    """Schrittzahl mit Tausenderleerzeichen."""
    return "nie" if n is None else f"{n:,}".replace(",", " ")


def schritte_liste(werte) -> str:
    """Eine Zahl, wenn alle Zufalls-Seeds dasselbe ergeben, sonst alle."""
    return schritte_text(werte[0]) if len(set(werte)) == 1 else ", ".join(schritte_text(x) for x in werte)


@st.cache_data(show_spinner=False)
def _beispiel(name, n, sigma_e, seed):
    return E.beispiel(name, n, sigma_e, seed)


@st.cache_data(show_spinner="Rechne 100 Läufe …")
def _e2(sigma_e, s, n):
    return E.zeichnen_e2(sigma_e, s, n)


st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧮 Modell schätzen, dann rechnen")
st.markdown(
    """
Eine Stellgröße ist hier eine **Zahl** (etwa eine Beschleunigung), und eine **Regel** berechnet sie aus dem Zustand. Wer weiß, dass die Strecke
**linear** ist, muss die Regel nicht probierend lernen: Er **schätzt das Modell** aus Daten und **rechnet** die für dieses Modell beste Regel
aus (bei bekannten Kosten). Weiter unten stehen der Vergleich mit einem **Kritiker** und mit REINFORCE, drei **🔬 Experimente**,
**🚧 Wo die Annahmen enden** und die **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/erst-messen-dann-rechnen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Wagen soll zum Ziel fahren, und eine Regel legt fest, wie stark er dabei beschleunigt. Statt diese Regel durch langes Probieren zu lernen, misst man zuerst, wie der Wagen auf eine Beschleunigung reagiert. Dann rechnet man aus, welche Regel dazu am günstigsten ist.

Beim Messen muss die Beschleunigung ein wenig zufällig schwanken. Sonst hängt sie nur vom Zustand ab, und man kann nicht trennen, was der Zustand bewirkt und was der Eingriff. Die Rechnung setzt voraus, dass der Wagen gleichmäßig reagiert. Lässt der Antrieb bei großen Befehlen nach oder ist er begrenzt, kann das Ergebnis deutlich schlechter sein.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/erst-messen-dann-rechnen-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Modell schätzen, dann rechnen", expanded=True):
    st.markdown(
        """
**Stetige Aktion:** Die Aktion ist nicht „links“ oder „rechts“, sondern eine Zahl u, zum Beispiel wie stark beschleunigt wird.
**Regel:** u = −K x. Aus dem Zustand x (Abweichung vom Ziel) folgt u. Die Zahlen in K heißen **Gewichte**.
**J/J\\*:** die mittleren Kosten je Schritt der gelernten Regel, geteilt durch die der besten Regel. 1 ist das Optimum, 1,05 heißt 5 % teurer.

**Das Verfahren in drei Schritten**
1. **Daten sammeln:** Eine Startregel (sie regelt schon, nur schwächer) stellt u; dazu kommt **Würfeln**, eine zufällige Änderung mit der Streuung σ. Je Schritt merken wir uns Zustand x, Stellgröße u und Folgezustand x′.
2. **Modell schätzen:** Die Strecke soll die Form x′ = A x + B u haben. A und B werden so gewählt, dass die Vorhersagen den gemessenen x′ möglichst nah kommen (**kleinste Quadrate**).
3. **Regel ausrechnen:** Mit den geschätzten A und B und den bekannten Kosten liefert die **Riccati-Gleichung** die für dieses Modell beste Regel.

**Warum Würfeln?** Ohne Würfeln ist u immer −K₀ x. Dann lässt sich nicht trennen, was x bewirkt und was u.

**Handbeispiel (eine Abweichung, wahre Werte a = 1, b = 1).** Zwei Übergänge (x, u, x′): (1, 0, 1) ohne Störung und (0, 1, 3/2) mit
Störung 1/2. Die kleinsten Quadrate liefern a = 1 und b = 3/2. Die Riccati-Gleichung mit diesen Werten gibt P = 4/3 und K = 1/2 statt 0,618:
J/J\\* = 1,030. Mit u = −x/2 ohne Würfeln, Daten (1; −1/2; 1/2) und (2; −1; 1), passen (a, b) = (1, 1), (3/2, 2) und (1/2, 0) gleich gut.
        """
    )

st.caption("🔗 Die Adresszeile spiegelt die Einstellungen der Seitenleiste – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()
    st.header("⚙️ Einstellungen")
    st.selectbox("Strecke", C.STRECKEN, format_func=lambda n: C.STRECKE_NAMEN[n], key="strecke_wahl",
                 help="Was geregelt wird. Alle drei sind linear mit quadratischen Kosten.")
    st.select_slider("Schritte in der Umgebung", options=C.N_STUFEN, key="n_slider",
                     help="Wie viele Übergänge (x, u, x′) zum Schätzen da sind.")
    st.select_slider("Würfelstreuung σ", options=C.SIGMA_STUFEN, key="sigma_slider", format_func=lambda s: zahl(s, 1),
                     help="Streuung der zufälligen Änderung der Stellgröße beim Datensammeln.")
    st.number_input("Zufalls-Seed des Beispiellaufs", *bounds("seed_input"), key="seed_input", step=1,
                    help="Bestimmt nur den einzelnen Lauf im wachsenden Beispiel; die Vergleiche nutzen feste Zufalls-Seeds.")
    st.button("🎲 Neuen Lauf würfeln", width="stretch", on_click=randomize_seed)

name = st.session_state["strecke_wahl"]
n = int(st.session_state["n_slider"])
sigma = float(st.session_state["sigma_slider"])
seed = int(st.session_state["seed_input"])
sync_query_params({"strecke_wahl": name, "n_slider": n, "sigma_slider": sigma, "seed_input": seed})

# --- Wachsendes Beispiel --------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis: ein Lauf, der wächst")
beispiel = _beispiel(name, n, sigma, seed)
st_strecke = E.strecke(name)
m1, m2, m3 = st.columns(3)
m1.metric("J/J* Modell, dieser Lauf", zahl(beispiel["j"]), help="1 ist das Optimum.")
m2.metric("J/J* Kritiker, dieselben Daten", zahl(beispiel["jk"]))
m3.metric("J/J* Startregel", zahl(beispiel["start"]), help="Die Regel, mit der die Daten gesammelt wurden, ohne Würfeln.")

K_dach = beispiel["K"]
st.markdown(
    f"""
| Größe | geschätzt | wahr bzw. beste |
|---|---|---|
| A | {matrix(beispiel['A'])} | {matrix(st_strecke.A)} |
| B | {matrix(beispiel['B'])} | {matrix(st_strecke.B)} |
| Regel K | {matrix(K_dach)} | {matrix(beispiel['K_opt'])} |
"""
)
st.caption(f"Geschätzt aus den ersten {n} Schritten dieses Laufs (Zufalls-Seed {seed}). Zeilen einer Matrix sind mit „;“ getrennt. „nicht schätzbar“: zu wenige verschiedene Daten.")
st.plotly_chart(build_beispiel(beispiel, n), width="stretch", key="beispiel_chart")
st.caption("Ein einzelner Lauf schwankt; über 100 Läufe steht der Vergleich unten.")

st.markdown("---")

# --- Kernfrage (E1) -----------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie viele Schritte braucht das Modell – und wie viele ein Kritiker?")
st.markdown(
    """
Zum Vergleich passt ein **Kritiker** (eine quadratische Funktion Q(x, u), die die Kosten jeder Stellgröße schätzt) **dieselben Daten** an und
verbessert die Regel Schritt für Schritt, ohne neue Daten zu sammeln. **REINFORCE** lernt die Regel direkt aus Versuchen. Alle Läufe starten
mit derselben Startregel.

REINFORCE steht hier für ein Verfahren **in Anlehnung an** Williams (1992): Restkosten je Schritt, die Basislinie aus demselben Stapel, normierte, natürliche oder gekappte Schritte. Die Sätze der Arbeit werden nicht in Anspruch genommen.
"""
)
v = E.vergleich(name, n, sigma)
kurven = E.e1_kurven(name, sigma)
reinforce = E.e1_reinforce(name)
c1, c2, c3, c4 = st.columns(4)
c1.metric("q90 J/J* Modell", zahl(v["modell"]["q90"]), help="90 % der 100 Läufe liegen darunter.")
c2.metric("q90 J/J* Kritiker", zahl(v["kritiker"]["q90"]))
c3.metric("unbrauchbar: Modell", f"{100 * v['modell']['unbrauchbar']:.0f} %", help="Instabil oder nicht schätzbar.")
c4.metric("unbrauchbar: Kritiker", f"{100 * v['kritiker']['unbrauchbar']:.0f} %",
          help="Instabil. Kann der Kritiker die Regel nicht verbessern, bleibt die Startregel; das zählt nicht als unbrauchbar.")
code, art, text = E.verdict_e1(v["modell"], v["kritiker"])
getattr(st, art)(text)
st.plotly_chart(build_vergleich(kurven, None if name == "skalar" else reinforce, n), width="stretch", key="vergleich_chart")
hinweis = (
    "Für diese Strecke zeigt das Bild keine REINFORCE-Kurve: Bei nur einem Gewicht ist jeder normierte Schritt gleich groß, die Kurve "
    "hinge am Raster der Schrittweiten."
    if name == "skalar"
    else "REINFORCE: 32 Läufe, je Budget die gemeinsam abgestimmte Einstellung, ohne die Würfelstreuung der Seitenleiste; unter 80 "
    "Schritten hat es noch keine Aktualisierung gemacht (vier Episoden je Schritt) und zeigt die Startregel."
)
st.caption(
    "q90 über 100 Läufe, Zufalls-Seed 1000, vorgerechnet. " + hinweis + " Die Kosten während des Datensammelns sind nicht gezählt."
)

with st.expander("Schritte bis „q90 höchstens 1,02“ (mehrere Zufalls-Seeds)"):
    d = E.daten()["schwellen"]
    zeilen = ["| Strecke | σ | Modell | Kritiker, dieselben Daten |", "|---|---|---|---|"]
    for s_name in C.STRECKEN:
        for s_e in (0.3, 1.0, 2.0):
            werte = [d["modell"][f"{s_name}|{s_e}"], d["kritiker"][f"{s_name}|{s_e}"]]
            zellen = []
            for w_ in werte:
                if any(x is None for x in w_):
                    zellen.append("nie bis 1 000")
                else:
                    lo, hi = min(w_), max(w_)
                    zellen.append(schritte_text(lo) if lo == hi else f"{schritte_text(lo)} bis {schritte_text(hi)}")
            zeilen.append(f"| {C.STRECKE_KURZ[s_name]} | {zahl(s_e, 1)} | {zellen[0]} | {zellen[1]} |")
    st.markdown("\n".join(zeilen))
    rein = d["reinforce_wagen"]
    ab_4000 = [s["ab"] for s in rein["4000"]]
    ab_16000 = [s["ab"] for s in rein["16000"]]
    st.markdown(
        f"REINFORCE am Wagen, drei Zufalls-Seeds: mit der für 16 000 Schritte abgestimmten Einstellung ab "
        f"{schritte_liste(ab_16000)} Schritten; mit der für 4 000 abgestimmten bei diesen drei Seeds bis 16 000 Schritte "
        f"{'nicht' if set(ab_4000) == {None} else schritte_liste(ab_4000)}."
    )
    st.caption(
        "Kleinstes Schrittbudget des Rasters, ab dem das q90 bei jedem größeren Budget höchstens 1,02 bleibt. Die Spanne gilt über die "
        "Zufalls-Seeds 1000 bis 5000 (Wagen) bzw. 1000 bis 3000 (die anderen). „nie bis 1 000“: bei mindestens einem Seed nicht erreicht."
    )

if st.button("PDF-Bericht erstellen", key="pdf_knopf"):
    st.session_state["pdf"] = (
        (name, n, sigma, seed),
        bericht(
            "Modell schätzen, dann rechnen",
            [("Strecke", C.STRECKE_NAMEN[name]), ("Schritte", n), ("Würfelstreuung", zahl(sigma, 1)), ("Zufalls-Seed", seed),
             ("J/J* Modell (Beispiellauf)", zahl(beispiel["j"])), ("J/J* Kritiker (Beispiellauf)", zahl(beispiel["jk"]))],
            [text],
        ),
    )
if st.session_state.get("pdf", ((), b""))[0] == (name, n, sigma, seed):
    st.download_button("⬇️ PDF herunterladen", st.session_state["pdf"][1], "modell_dann_lqr.pdf", "application/pdf", key="pdf_download")

st.markdown("---")

# --- E2 -----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Was leistet das Würfeln?")
st.markdown("Die einfachste Strecke (eine Abweichung, wahr a = 1, b = 1): Jeder Punkt ist die Schätzung eines Laufs.")
e2a, e2b, e2c = st.columns(3)
with e2a:
    e2_sigma = st.select_slider("Würfelstreuung σ", options=C.E2_SIGMA, value=0.0, key="e2_sigma", format_func=lambda s: zahl(s, 2))
with e2b:
    e2_s = st.select_slider("Störung s", options=C.E2_STOERUNG, value=0.5, key="e2_s", format_func=lambda s: zahl(s, 2))
with e2c:
    e2_n = st.select_slider("Schritte", options=C.E2_N, value=64, key="e2_n")
z2 = _e2(float(e2_sigma), float(e2_s), int(e2_n))
code2, art2, text2 = E.verdict_e2(z2)
getattr(st, art2)(text2)
st.plotly_chart(build_punktwolke(z2["a"], z2["b"]), width="stretch", key="e2_chart")
st.caption("100 Läufe, Zufalls-Seed 1000. Punkte außerhalb des Fensters liegen am Rand.")

st.markdown("---")

# --- E3 -----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Was tut eine Stellgrenze?")
st.markdown(
    "Am Wagen: Der Antrieb liefert höchstens u_max. Gewürfelt wird trotzdem um den Befehl herum. Die Schätzung nimmt die **angelegte** "
    f"Stellgröße (nach der Grenze) oder, mit Haken, die **befohlene**. {C.E3_N} Schritte je Lauf."
)
e3a, e3b, e3c = st.columns(3)
with e3a:
    e3_um = st.select_slider("Stellgrenze u_max", options=C.E3_UMAX, value=0.5, key="e3_umax", format_func=lambda u: zahl(u, 1))
with e3b:
    e3_bef = st.checkbox("befohlenes u verwenden", value=False, key="e3_befohlen")
with e3c:
    e3_sigma = st.select_slider("Würfelstreuung σ", options=C.E3_SIGMA, value=1.0, key="e3_sigma", format_func=lambda s: zahl(s, 1))
grenze = E.e3_grenze(float(e3_um))
zelle = E.e3_zelle(float(e3_um), float(e3_sigma))
j_ang = E.aus_json(zelle["angelegt"]["werte"][0])
j_bef = E.aus_json(zelle["befohlen"]["werte"][0])
richtig = E.aus_json(grenze["richtig_geklemmt"])
code3, art3, text3 = E.verdict_e3(j_ang, j_bef, richtig, bool(e3_bef))
getattr(st, art3)(text3)
st.plotly_chart(
    build_grenze({"angelegtes u": j_ang, "befohlenes u": j_bef, "richtiges Modell, geklemmt": richtig,
                  "beste lineare Regel": E.aus_json(grenze["beste_lineare"])}),
    width="stretch", key="e3_chart",
)
wahl = "befohlen" if e3_bef else "angelegt"
w3 = zelle[wahl]
st.markdown(
    f"""
| Gewählt: {wahl}es u | Wert |
|---|---|
| geschätztes B (Wirkung auf die Geschwindigkeit; wahr 1) | {zahl(w3['b'], 2)} |
| geschätzte Regel K (Median) | {matrix([w3['K']])} |
| Regel des richtigen Modells | {matrix([grenze['K_opt']])} |
| q90 von J/J* | {zahl(E.aus_json(w3['werte'][1]))} |
"""
)
st.caption(
    f"Median über {C.LAEUFE_GRENZE} Läufe (Zufalls-Seed 1000); J/J* gegen die Gitterregel (simulierte Kosten, gleiche Würfe, 4 000 Läufe, "
    f"600 Schritte). Werte knapp unter 1 liegen an der Ungenauigkeit des Gitters. Die Grenze wirkt auch beim Sammeln der Daten."
)

st.markdown("---")

# --- E4 -----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Gegenfall – der Antrieb sättigt")
st.markdown(
    "Am Wagen wirkt u nur als **u / √(1 + u²)**: kleine Befehle fast ganz, große immer schwächer. Das Modell nimmt weiter eine lineare "
    "Wirkung an."
)
e4a, e4b, e4c = st.columns(3)
with e4a:
    e4_sigma = st.select_slider("Würfelstreuung σ", options=C.E4_SIGMA, value=1.0, key="e4_sigma", format_func=lambda s: zahl(s, 1))
with e4b:
    e4_n = st.select_slider("Schritte", options=C.E4_N, value=1000, key="e4_n")
with e4c:
    e4_an = st.toggle("Antrieb sättigt", value=True, key="e4_an")
e4 = E.e4_modell(bool(e4_an), float(e4_sigma), int(e4_n))
e4_gross = E.e4_modell(bool(e4_an), float(e4_sigma), C.E4_N[-1])
re_gross = E.e4_reinforce(bool(e4_an), C.E4_BUDGETS_REINFORCE[-1])
m4, q4 = E.aus_json(e4["werte"][0]), E.aus_json(e4["werte"][1])
code4, art4, text4 = E.verdict_e4(bool(e4_an), m4, E.aus_json(e4_gross["werte"][0]), E.aus_json(re_gross["werte"][0]), q4)
getattr(st, art4)(text4)
st.plotly_chart(build_antrieb(C.SAETTIGUNG_C if e4_an else None, e4["b"], e4["u_rms"]), width="stretch", key="e4_chart")
zeilen4 = ["| Schritte | Modell, Median | REINFORCE, Median |", "|---|---|---|"]
for nn in C.E4_N:
    mm = zahl(E.aus_json(E.e4_modell(bool(e4_an), float(e4_sigma), nn)["werte"][0]))
    rr = zahl(E.aus_json(E.e4_reinforce(bool(e4_an), nn)["werte"][0])) if nn in C.E4_BUDGETS_REINFORCE else "–"
    zeilen4.append(f"| {nn} | {mm} | {rr} |")
st.markdown("\n".join(zeilen4))
st.caption(
    f"Median über {C.LAEUFE_GRENZE} Läufe (Zufalls-Seed 1000). Vergleichswert mit Sättigung: die beste lineare Regel (Gittersuche, simuliert); ohne: die "
    "beste Regel. REINFORCE ist auf der gesättigten Strecke neu abgestimmt (Zufalls-Seed 500) und würfelt mit seiner eigenen Streuung. "
    "Ein Modell mit passender nichtlinearer Form wird hier nicht geschätzt."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Strecke ist linear.** | Beim sättigenden Antrieb bleibt das Modell im Median über der besten linearen Regel, sobald σ groß ist; mehr als 1 000 Schritte ändern daran wenig (Experiment oben). | Direktes Lernen (REINFORCE) oder eine passendere Modellklasse |
| **Gewürfelt wird genug.** | Ohne Würfeln ist das Modell nicht bestimmbar: die Daten passen zu vielen (A, B). | Kritiker und REINFORCE brauchen ebenfalls Würfeln |
| **Keine enge Stellgrenze.** | Die ausgerechnete Regel weiß von der Grenze nichts; bei sehr enger Grenze liegt sie auch mit richtigem Modell weit über der Gitterregel. | Rechnen mit der Grenze (Regelung mit Nebenbedingungen) |
| **Die Kosten sind bekannt.** | Q und R der Kosten werden vorgegeben, nur die Strecke wird geschätzt. | hier nicht behandelt |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/erst-messen-dann-rechnen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die Kostenmatrizen $Q$ und $R$, eine Startregel $u = -K_0 x$ und Übergänge $(x, u, x')$ aus der Umgebung. Gesucht ist eine Regel $u = -Kx$ mit kleinen mittleren Kosten. Die Strecke selbst ist unbekannt, ihre lineare Form ist angenommen.

| Symbol | Bedeutung |
|---|---|
| $x$, $u$ | Zustand (Abweichung vom Ziel) und Stellgröße |
| $A$, $B$ | Matrizen der Strecke, die Schätzungen haben ein Dach |
| $K$, $K_0$ | gelernte Regel und Startregel |
| $\sigma$, $\varepsilon$ | Streuung des Würfelns und Würfelwert aus $N(0,1)$ |
| $s$, $w$ | Streuung der Störung und Störung |
| $J(K)$ | mittlere Kosten je Schritt der Regel |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/erst-messen-dann-rechnen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: Kosten Q und R, eine Startregel und Übergänge aus der Umgebung. Gesucht: eine Regel u = −K x mit kleinen mittleren Kosten.

| Symbol | Bedeutung |
|---|---|
| x | Zustand (Abweichung vom Ziel), n Zahlen |
| u | Stellgröße (die Aktion), m Zahlen |
| w | Störung, greift wie u an |
| A, B | Matrizen der Strecke; die Schätzungen tragen ein Dach |
| Q, R | Gewichte der Zustands- und Stellkosten (bekannt) |
| K | Gewichte der Regel |
| σ | Streuung des Würfelns beim Datensammeln |

**Strecke:** $x_{t+1} = A x_t + B (u_t + w_t)$, $w_t \sim \mathcal N(0, s^2 I)$, Kosten je Schritt $x_t^\top Q x_t + u_t^\top R u_t$.

**Schätzung:** $(\hat A, \hat B) = \arg\min_{A,B} \sum_t \lVert x_{t+1} - A x_t - B u_t \rVert^2$ mit $u_t = -K_0 x_t + \sigma \varepsilon_t$.
Ohne Würfeln ($\sigma = 0$) ist $u_t = -K_0 x_t$ und die Lösung nicht eindeutig.

**Regel:** Mit $P$ als Lösung von $P = Q + \hat A^\top P \hat A - \hat A^\top P \hat B (R + \hat B^\top P \hat B)^{-1} \hat B^\top P \hat A$ ist
$K = (R + \hat B^\top P \hat B)^{-1} \hat B^\top P \hat A$.

**Maß:** $J(K) = \operatorname{Spur}\big((Q + K^\top R K)\,\Sigma\big)$ mit $\Sigma = M \Sigma M^\top + s^2 B B^\top$, $M = A - B K$; $J/J^* = J(K) / J(K^*)$.

**Was nicht in den Formeln steht:** An der Stellgrenze wird u auf $[-u_{max}, u_{max}]$ geklemmt; dort gibt es keine Formel, der
Vergleichswert ist eine Gitterrechnung (Wertiteration) mit anschließender Simulation. Der Kritiker schätzt $Q(x,u)$ als quadratische Funktion
mit LSTD (einem Verfahren der kleinsten Quadrate für die Bellman-Gleichung).

**Literatur** (nur die genannten Abschnitte gelesen). Tu und Recht (2019, arXiv 1812.03565, Abschnitte 1 bis 3) beweisen für besondere
linear-quadratische Instanzen, dass das Modellverfahren asymptotisch weniger Daten braucht als REINFORCE. Mania, Guy und Recht (2018,
arXiv 1803.07055, Abschnitte 1 bis 3 sowie der dritte Teil von Abschnitt 4) finden auf einer kleinen linear-quadratischen Aufgabe, dass das Modellverfahren um
Größenordnungen weniger Daten braucht als Zufallssuche und Kritiker. Die Zahlen auf dieser Seite sind eigene Messungen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
