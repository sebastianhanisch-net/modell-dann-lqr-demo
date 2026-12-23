"""Feste Annahmen, Reglergrenzen, abgestimmte Einstellungen und Farben.

Die Einstellungen der Lernverfahren stammen aus der gemeinsamen Abstimmung der Reihe (je Verfahren, Strecke und Budget: Abstimmung auf
Zufalls-Seed 500 mit 16 Läufen, gewählt nach Anteil instabiler Läufe, Median, q90); gemessen wird auf Zufalls-Seed 1000."""

# --- Strecken -------------------------------------------------------------------------------------------------------------------------------
STRECKEN = ("skalar", "wagen", "doppelwagen")
STRECKE_NAMEN = {"skalar": "Eine Abweichung (skalar)", "wagen": "Wagen (Ort und Geschwindigkeit)", "doppelwagen": "Zwei Wagen"}
STRECKE_KURZ = {"skalar": "skalar", "wagen": "Wagen", "doppelwagen": "Doppelwagen"}
STARTFAKTOR = 0.6                     # Startregel = 0,6 mal die beste Regel (stabil)
EPISODE = 50                          # Länge der Episoden beim Datensammeln

# --- Zufall ---------------------------------------------------------------------------------------------------------------------------------
SEED_MESSEN = 1000
SEED_ABSTIMMEN = 500
SEEDS_SCHWELLEN = (1000, 2000, 3000, 4000, 5000)            # Wagen
SEEDS_SCHWELLEN_ANDERE = (1000, 2000, 3000)                 # die beiden anderen Strecken
SEED_SIMULATION = 9001               # gemeinsame Würfe für die simulierten Kosten (Stellgrenze, Sättigung)

LAEUFE_MODELL = 100                   # Läufe für Modell und Kritiker auf denselben Daten
LAEUFE_REINFORCE = 32
LAEUFE_GRENZE = 20                    # Läufe je Zelle in E3 und E4
SIM_LAEUFE, SIM_T, SIM_EINLAUF = 4000, 600, 100

# --- Haupteinstellungen ----------------------------------------------------------------------------------------------------------------------
N_STUFEN = (3, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1000, 2000, 4000)
SIGMA_STUFEN = (0.1, 0.3, 1.0, 2.0)
SEED_MAX = 10_000
DEFAULT_STRECKE = "wagen"
DEFAULT_N = 8
DEFAULT_SIGMA = 2.0
DEFAULT_SEED = 0

# Raster für die Schwellen „Schritte bis q90 <= 1,02“ (feiner als der Regler)
N_SCHWELLE = (4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 256, 384, 512, 1000)
SCHWELLE = 1.02

# Budgets der gemeinsamen Abstimmung für REINFORCE (Schritte je Lauf)
BUDGETS_REINFORCE = (16, 64, 256, 1000, 4000, 16000, 64000)


def _r(sigma, alpha, schritt, T):
    return dict(sigma=sigma, alpha=alpha, schritt=schritt, dmax=None if schritt == "norm" else 0.1, T=T, E=4)


REINFORCE_ABGESTIMMT = {
    "skalar": {
        16: _r(0.1, 0.01, "norm", 20), 64: _r(0.1, 0.01, "norm", 20), 256: _r(1.0, 0.1, "norm", 20),
        1000: _r(1.0, 0.1, "norm", 20), 4000: _r(0.3, 0.1, "norm", 50), 16000: _r(1.0, 0.01, "norm", 20),
        64000: _r(1.0, 0.01, "norm", 50),
    },
    "wagen": {
        16: _r(0.1, 0.01, "norm", 20), 64: _r(0.1, 0.01, "norm", 20), 256: _r(1.0, 0.03, "natur", 20),
        1000: _r(1.0, 0.03, "natur", 20), 4000: _r(1.0, 0.01, "natur", 20), 16000: _r(0.3, 0.03, "natur", 20),
        64000: _r(1.0, 0.01, "norm", 50),
    },
    "doppelwagen": {
        16: _r(0.1, 0.01, "norm", 20), 64: _r(0.1, 0.01, "norm", 20), 256: _r(1.0, 0.03, "natur", 20),
        1000: _r(1.0, 0.03, "natur", 20), 4000: _r(1.0, 0.01, "natur", 20), 16000: _r(0.3, 0.03, "norm", 20),
        64000: _r(1.0, 0.01, "norm", 20),
    },
}

# Abgestimmter Kritiker der Reihe (laufende Fassung, ein Fit je `jede` Schritte)
KRITIKER_ABGESTIMMT = {"sigma_e": 1.0, "jede": 20}

# --- E2 ---------------------------------------------------------------------------------------------------------------------------------------
E2_SIGMA = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0)
E2_STOERUNG = (0.05, 0.2, 0.5, 1.0, 3.0)
E2_N = (16, 64, 256, 1000, 4000)

# --- E3 Stellgrenze -----------------------------------------------------------------------------------------------------------------------
E3_UMAX = (0.2, 0.3, 0.5, 1.0)
E3_SIGMA = (0.3, 1.0, 2.0)
E3_N = 1000
# Vergleichswert J* je Stellgrenze: simulierte Kosten der Gitterregel (mdl_welt.vergleichswert_grenze, Zufalls-Seed 9001, 4 000 Läufe, 600
# Schritte, Einlauf 100), vorgerechnet; tools/mdl_erzeugen.py --check rechnet ihn nach.
J_GITTER = {0.2: 0.8244, 0.3: 0.2803, 0.5: 0.1902, 1.0: 0.1848}

# --- E4 Sättigung ---------------------------------------------------------------------------------------------------------------------------
SAETTIGUNG_C = 1.0                    # der Antrieb wirkt als u / wurzel(1 + (u/c)^2)
E4_SIGMA = (0.1, 0.3, 0.5, 1.0, 2.0)
E4_N = (16, 64, 256, 1000, 4000, 16000)
E4_BUDGETS_REINFORCE = (1000, 4000, 16000)

# --- Farben -----------------------------------------------------------------------------------------------------------------------------------
FARBE_MODELL = "#1f77b4"
FARBE_KRITIKER = "#d62728"
FARBE_REINFORCE = "#2ca02c"
FARBE_GRAU = "#888888"
FARBE_WAHR = "#111111"

# --- Presets ------------------------------------------------------------------------------------------------------------------------------------
# Jedes Preset setzt die Regler der Seitenleiste; die erwartete Verdikt-Zeile steht in PRESET_VERDIKT (im Test geprüft).
PRESETS = {
    "Wagen, kräftig würfeln": {"strecke": "wagen", "n": 8, "sigma_e": 2.0, "seed": 0},
    "Wagen, leise würfeln": {"strecke": "wagen", "n": 16, "sigma_e": 0.3, "seed": 0},
    "Viele Daten": {"strecke": "wagen", "n": 1000, "sigma_e": 1.0, "seed": 0},
    "Zu wenig Daten": {"strecke": "wagen", "n": 4, "sigma_e": 0.3, "seed": 0},
    "Zwei Wagen": {"strecke": "doppelwagen", "n": 32, "sigma_e": 1.0, "seed": 0},
}
PRESET_HELP = {
    "Wagen, kräftig würfeln": "8 Schritte, Würfelstreuung 2",
    "Wagen, leise würfeln": "16 Schritte, Würfelstreuung 0,3",
    "Viele Daten": "1 000 Schritte: beide Verfahren liegen dicht am Optimum",
    "Zu wenig Daten": "4 Schritte: oft nicht brauchbar",
    "Zwei Wagen": "4 Zustände, 2 Stellgrößen, 32 Schritte",
}
PRESET_VERDIKT = {
    "Wagen, kräftig würfeln": "modell_vorn",
    "Wagen, leise würfeln": "modell_vorn",
    "Viele Daten": "gleich",
    "Zu wenig Daten": "zu_wenig",
    "Zwei Wagen": "modell_vorn",
}
