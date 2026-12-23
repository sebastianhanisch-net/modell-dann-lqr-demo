"""Plotly-Figuren; alle Achsen fest."""

import numpy as np
import plotly.graph_objects as go

import mdl_constants as C
from mdl_antrieb import wirkung

DECKEL = 100.0          # J/J* - 1 über diesem Wert (oder unbrauchbar) wird oben am Rand gezeichnet
BODEN = 1e-6


def _fest(fig: go.Figure, hoehe: int = 380) -> go.Figure:
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25))
    return fig


def _abstand(werte) -> list:
    """J/J* - 1 für die logarithmische Achse; unbrauchbar (inf) liegt am oberen Rand."""
    return [DECKEL if not np.isfinite(w) else float(min(max(w - 1.0, BODEN), DECKEL)) for w in werte]


def build_beispiel(b: dict, n_gewaehlt: int) -> go.Figure:
    """Ein Lauf: Abstand zum Optimum über die Schritte, Modell und Kritiker auf denselben Daten, Startregel als Linie."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=b["n"], y=_abstand(b["modell"]), name="Modell schätzen", mode="lines+markers",
                             line=dict(color=C.FARBE_MODELL)))
    fig.add_trace(go.Scatter(x=b["n"], y=_abstand(b["kritiker"]), name="Kritiker (dieselben Daten)", mode="lines+markers",
                             line=dict(color=C.FARBE_KRITIKER)))
    fig.add_hline(y=max(b["start"] - 1.0, BODEN), line=dict(color=C.FARBE_GRAU, dash="dash"), annotation_text="Startregel")
    fig.add_vline(x=n_gewaehlt, line=dict(color=C.FARBE_GRAU, width=1))
    fig.update_xaxes(type="log", title="Schritte in der Umgebung")
    fig.update_yaxes(type="log", title="J/J* − 1 (oben: unbrauchbar)", range=[np.log10(BODEN) - 0.2, np.log10(DECKEL) + 0.2])
    return _fest(fig)


def build_vergleich(kurven: dict, reinforce: dict | None, n_gewaehlt: int) -> go.Figure:
    """q90 über die Schritte: Modell, Kritiker (100 Läufe) und, wenn übergeben, REINFORCE (32 Läufe)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=kurven["n"], y=_abstand([z["q90"] for z in kurven["modell"]]), name="Modell schätzen",
                             mode="lines+markers", line=dict(color=C.FARBE_MODELL)))
    fig.add_trace(go.Scatter(x=kurven["n"], y=_abstand([z["q90"] for z in kurven["kritiker"]]), name="Kritiker (dieselben Daten)",
                             mode="lines+markers", line=dict(color=C.FARBE_KRITIKER)))
    if reinforce is not None:
        fig.add_trace(go.Scatter(x=reinforce["n"], y=_abstand([z["q90"] for z in reinforce["werte"]]), name="REINFORCE",
                                 mode="lines+markers", line=dict(color=C.FARBE_REINFORCE)))
    fig.add_hline(y=C.SCHWELLE - 1.0, line=dict(color=C.FARBE_GRAU, dash="dot"), annotation_text="2 % über dem Optimum")
    fig.add_vline(x=n_gewaehlt, line=dict(color=C.FARBE_GRAU, width=1))
    fig.update_xaxes(type="log", title="Schritte in der Umgebung", range=[np.log10(2.5), np.log10(80000)])
    fig.update_yaxes(type="log", title="q90 von J/J* − 1 (oben: unbrauchbar)", range=[np.log10(BODEN) - 0.2, np.log10(DECKEL) + 0.2])
    return _fest(fig, 420)


E2_BEREICH = (-0.2, 2.2)


def build_punktwolke(a: np.ndarray, b: np.ndarray) -> go.Figure:
    """Geschätzte (a, b) je Lauf; wahr ist (1, 1). Werte außerhalb des Fensters liegen am Rand."""
    lo, hi = E2_BEREICH
    ok = np.isfinite(a) & np.isfinite(b)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.clip(a[ok], lo, hi), y=np.clip(b[ok], lo, hi), mode="markers", name="Schätzung je Lauf",
                             marker=dict(color=C.FARBE_MODELL, size=7, opacity=0.7)))
    fig.add_trace(go.Scatter(x=[1.0], y=[1.0], mode="markers", name="wahr: a = 1, b = 1",
                             marker=dict(color=C.FARBE_WAHR, size=13, symbol="x")))
    fig.update_xaxes(title="geschätztes a", range=[lo, hi])
    fig.update_yaxes(title="geschätztes b", range=[lo, hi])
    if not ok.any():
        fig.add_annotation(x=1.0, y=1.6, text="kein Lauf schätzbar", showarrow=False, bgcolor="rgba(255,255,255,0.88)")
    return _fest(fig)


def build_grenze(werte: dict) -> go.Figure:
    """Median von J/J* gegen die Gitterregel für die vier Regeln."""
    namen = list(werte)
    y = [min(w, 4.5) if np.isfinite(w) else 4.5 for w in werte.values()]
    text = ["unbrauchbar" if not np.isfinite(w) else f"{w:.3f}".replace(".", ",") for w in werte.values()]
    farben = [C.FARBE_MODELL, C.FARBE_KRITIKER, C.FARBE_GRAU, C.FARBE_REINFORCE]
    fig = go.Figure(go.Bar(x=namen, y=y, text=text, textposition="outside", marker_color=farben[:len(namen)]))
    fig.add_hline(y=1.0, line=dict(color=C.FARBE_WAHR, dash="dot"))
    fig.update_yaxes(title="J/J* (Gitterregel = 1)", range=[0, 5.0])
    fig.update_layout(showlegend=False)
    return _fest(fig)


def build_antrieb(c, b_dach: float, u_rms: float) -> go.Figure:
    """Wahre Wirkung des Antriebs gegen die geschätzte Gerade b·u; grau: Größenordnung der in den Daten befohlenen Stellgröße."""
    u = np.linspace(-4, 4, 201)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=u, y=wirkung(u, c), name="wahre Wirkung", mode="lines", line=dict(color=C.FARBE_WAHR)))
    fig.add_trace(go.Scatter(x=u, y=b_dach * u, name="geschätzt: b·u", mode="lines", line=dict(color=C.FARBE_MODELL, dash="dash")))
    if u_rms is not None:
        fig.add_vrect(x0=-u_rms, x1=u_rms, fillcolor=C.FARBE_GRAU, opacity=0.15, line_width=0,
                      annotation_text="±u (quadr. Mittel)", annotation_position="top left")
    fig.update_xaxes(title="befohlene Stellgröße u", range=[-4, 4])
    fig.update_yaxes(title="Wirkung auf die Geschwindigkeit", range=[-2.5, 2.5])
    return _fest(fig)
