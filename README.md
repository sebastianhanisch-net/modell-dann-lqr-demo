# Modell schätzen, dann rechnen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-modell-dann-lqr-demo.streamlit.app/)**

Demo der Reihe „Stetige Aktionen“ in den Konzepte-Demos für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Reihe fragt, was sich ändert, wenn die Aktion eine
Zahl ist und eine Regel u = −K x mit wenigen Gewichten aus Schritten gelernt wird. Vorher geht es darum, dass ein **Kritiker** die Richtung der Verbesserung liefert. Diese Demo prüft den Weg,
der die meiste Annahme nimmt: Wer weiß, dass die Strecke linear ist, **schätzt das Modell** und **rechnet die Regel aus**.

Vehikel sind ein Wagen (Ort und Geschwindigkeit, die Stellgröße ist die Beschleunigung), dazu eine Strecke mit einer Abweichung und zwei Wagen.

## Warum dieses Problem

Aus Daten erst ein Modell zu schätzen und dann zu optimieren, ist der nächstliegende Gedanke. Die Frage ist, wie viele Schritte das braucht, verglichen mit Verfahren, die nichts über die Form
der Strecke wissen, und wo die Rechnung nicht mehr stimmt.

## Modell

- **Strecke:** x_neu = A x + B (u + w), w Störung mit Streuung s; Kosten je Schritt x'Qx + u'Ru. Q und R sind vorgegeben, A und B nicht.
- **Regel:** u = −K x. Die beste Regel K* folgt aus der Riccati-Gleichung.
- **Maß:** J/J* = mittlere Kosten je Schritt der gelernten Regel ohne Würfeln durch die der besten Regel. 1 ist das Optimum. „Unbrauchbar“ heißt: die Regel ist instabil oder das Modell aus den
  Daten nicht bestimmbar. Kann der Kritiker die Regel nicht verbessern, bleibt die Startregel; das zählt nicht als unbrauchbar.
- **Daten:** Episoden zu 50 Schritten, gestellt von der Startregel 0,6·K* plus Würfeln mit der Streuung σ.
- **q90:** 90 % der Läufe liegen darunter.

## Methodik

- **Modell schätzen:** kleinste Quadrate für [A B], dann Riccati mit den bekannten Q und R.
- **Kritiker auf denselben Daten:** eine quadratische Funktion Q(x, u), angepasst über die Bellman-Gleichung (LSTD); die Regel wird ohne neue Daten bis zu 15-mal verbessert.
- **REINFORCE:** die Regel direkt aus Versuchen. Die Einstellung je Budget und Strecke ist auf eigenen Zufalls-Seeds abgestimmt und auf anderen gemessen.
- Zufall: SplitMix64, Zufalls-Seeds sind angegeben. Die Daten einer Zelle sind für Modell und Kritiker dieselben.
- **Zum Namen:** „REINFORCE“ steht hier für ein Verfahren in Anlehnung an Williams (1992, Machine Learning 8, 229–256, Abschnitte 4 bis 6), nicht für dessen Verfahren unverändert: Die Demo verrechnet je Schritt die Restkosten der Episode (in der Arbeit: eine Bewertung am Episodenende, den Fall je Schritt deutet sie nur an) und schätzt die Basislinie aus demselben Stapel (dort darf die Basislinie nicht von den Ausgaben der Politik abhängen). Auch normierte, natürliche oder gekappte Schritte gehen über ihre Form hinaus (dort hängt die Schrittweite höchstens von den Gewichten und der Zeit ab). Die Sätze der Arbeit nimmt die Demo deshalb nicht in Anspruch.

## Befunde (gemessen, keine Behauptungen)

**Kurz:** Wer weiß, dass die Strecke linear ist, schätzt A und B und rechnet die dafür beste Regel aus. Am Wagen reichen dafür bei kräftigem Würfeln (σ = 2) 6 bis 8 Schritte, bis 90 % der Läufe
höchstens 2 % über dem Optimum liegen (100 Läufe, Zufalls-Seeds 1000 bis 5000). Ein Kritiker auf denselben Daten braucht dort 16 bis 20 Schritte. REINFORCE braucht am Wagen 10 000 Schritte
(32 Läufe, Zufalls-Seeds 1000 bis 3000, die für 16 000 Schritte abgestimmte Einstellung, Raster in 2 000er-Schritten). Diese Zahlen gelten ohne Stellgrenze und bei linearer Strecke, die für
Modell und Kritiker bei σ = 2. Bei leiserem Würfeln braucht es mehr Schritte (am Wagen mit σ = 0,3: Modell 40 bis 56).

### Wie viele Schritte braucht das Modell, wie viele ein Kritiker?

Kleinste Schrittzahl eines Rasters von 4 bis 1 000, ab der das q90 von J/J* bei dieser und allen größeren Zahlen höchstens 1,02 bleibt. 100 Läufe je Zelle; die Spanne gilt über die
Zufalls-Seeds 1000 bis 5000 (Wagen) bzw. 1000 bis 3000 (die beiden anderen Strecken). Die Daten sind für beide Verfahren dieselben.

| Strecke | σ | Modell | Kritiker |
|---|---|---|---|
| Wagen | 2 | 6 bis 8 | 16 bis 20 |
| Wagen | 1 | 10 bis 12 | 32 bis 40 |
| Wagen | 0,3 | 40 bis 56 | 256 bis 384 |
| Zwei Wagen | 2 | 12 bis 14 | 48 |
| Zwei Wagen | 1 | 24 | 96 |
| Zwei Wagen | 0,3 | 80 bis 96 | 1 000 |
| Eine Abweichung | 2 | 12 bis 14 | 28 |
| Eine Abweichung | 1 | 28 bis 40 | 56 bis 80 |
| Eine Abweichung | 0,3 | 80 bis 160 | 512 bis 1 000 |

Auf diesem Raster braucht der Kritiker in allen 33 Paaren aus Strecke, σ und Zufalls-Seed mindestens doppelt so viele Schritte wie das Modell. Rechnet man jede ganze Schrittzahl, sind es bei
drei Paaren der Strecke mit einer Abweichung nur gut das 1,9-fache.

**REINFORCE am Wagen** (32 Läufe, Zufalls-Seeds 1000 bis 3000, Schrittzahlen 1 000, 2 000, 4 000 und dann in Schritten von 2 000 bis 16 000): mit der für 16 000 Schritte abgestimmten
Einstellung erreicht es q90 ≤ 1,02 bei allen drei Seeds ab 10 000 Schritten, mit der für 4 000 abgestimmten bei diesen drei Seeds bis 16 000 Schritte nicht (kleinste Werte knapp über 1,02). REINFORCE hat eine
eigene Würfelstreuung.

**Der Kritiker der Reihe** lernt laufend aus neuen Daten statt aus denselben (32 Läufe, Wagen, Zufalls-Seeds 1000 bis 5000, ein Fit je 20 Schritte): 20 bis 40 Schritte bei σ = 2, 40 bis 60
bei σ = 1. Mit einem Fit je 10 Schritte bleibt das q90 bei σ = 1 bei einem der fünf Seeds bis 1 000 Schritte nicht dauerhaft bei höchstens 1,02.

### Dieselben Daten, 16 Schritte

σ = 1, 100 Läufe, Zufalls-Seed 1000; J/J* als Median / q90:

| Strecke | Modell | Kritiker |
|---|---|---|
| Wagen | 1,002 / 1,009 | 1,013 / 1,105 (2 % unbrauchbar) |
| Zwei Wagen | 1,011 / 1,038 | 46 % unbrauchbar, 53 % bleiben bei der Startregel |

Bei zwei Wagen hat der Kritiker 22 Unbekannte, aber nur 16 Übergänge: kaum ein Lauf wird verbessert.

### Was leistet das Würfeln?

Eine Abweichung (wahr a = 1, b = 1), Störung s = 0,5, 100 Läufe, Zufalls-Seed 1000.

| Würfelstreuung σ | Schritte | Ergebnis |
|---|---|---|
| 0 | 64 und 4 000 | a und b in keinem Lauf bestimmbar |
| 0,03 | 64 | 23 % unbrauchbar |
| 0,03 | 4 000 | q90 1,003 |
| 1 | 64 | q90 1,008 |

Bei großer Störung (s = 3) und kleinem σ = 0,03 sind nach 64 Schritten 4 % der Läufe unbrauchbar, nach 4 000 Schritten aber 24 %: mehr Daten helfen hier nicht sofort.

**Am Wagen braucht die Modellschätzung keine stabilisierende Startregel** (σ = 2, 100 Läufe, Zufalls-Seed 1000): Mit Daten aus K = 0, also ohne Regelung, liegt das Modell nach 8 Schritten bei J/J* 1,003 / 1,015
und nach 16 bei 1,001 / 1,003 (Median / q90).

### Stellgrenze (Wagen)

Der Antrieb liefert höchstens u_max, auch beim Sammeln der Daten. J/J* gegen eine Gitterregel, die die Grenze kennt (simulierte Kosten, gleiche Würfe, 4 000 Läufe, 600 Schritte);
1 000 Schritte Daten je Lauf, Median über 20 Läufe, Zufalls-Seed 1000.

| u_max | richtiges Modell, Regel geklemmt | beste lineare Regel | angelegtes u (σ = 0,3 / 1 / 2) | befohlenes u (σ = 0,3 / 1 / 2) |
|---|---|---|---|---|
| 0,2 | 2,72 | 1,01 | 2,66 / 2,57 / 2,65 | 1,42 / 1,20 / 1,24 |
| 0,3 | 1,05 | 1,00 | 1,05 / 1,05 / 1,05 | 1,22 / 1,40 / 1,61 |
| 0,5 | 1,00 | 1,00 | 1,00 / 1,00 / 1,00 | 1,11 / 1,73 / 2,23 |
| 1,0 | 1,00 | 1,00 | 1,00 / 1,00 / 1,00 | 1,00 / 1,50 / 4,02 |

Werte knapp unter 1 entstehen durch die Ungenauigkeit des Gitters. Bei Grenze 0,2 verliert auch die Regel des richtigen Modells, obwohl eine andere lineare Regel fast optimal wäre:
Die Riccati-Rechnung weiß von der Grenze nichts. Dort hilft der Fehler, das befohlene u zu verwenden, zufällig. Ab Grenze 0,3 ist das angelegte u die richtige Wahl; mit dem befohlenen wird B
zu klein geschätzt und die Regel zu kräftig (bei Grenze 1,0 und σ = 0,3 ist davon noch nichts zu sehen).

### Gegenfall: der Antrieb sättigt

Am Wagen wirkt u nur als u / √(1 + u²). Das Modell nimmt weiter eine lineare Wirkung an. J/J* gegen die beste **lineare** Regel auf dieser Strecke (Gittersuche, simuliert), Median über
20 Läufe, Zufalls-Seed 1000.

| Verfahren | 16 Schritte | 1 000 Schritte | 16 000 Schritte |
|---|---|---|---|
| Modell, σ = 0,1 | 1,074 | 1,009 | 1,013 |
| Modell, σ = 0,3 | 1,057 | 1,033 | 1,035 |
| Modell, σ = 1 | 1,300 | 1,481 | 1,469 |
| Modell, σ = 2 | 2,519 | 3,048 | 3,045 |
| REINFORCE, auf dieser Strecke neu abgestimmt | – | 1,018 | 1,004 |

Bei kleinem σ bleiben die Befehle im fast linearen Bereich und das Modell kommt nahe heran. Bei 1 000 Schritten gilt: je größer σ, desto stärker liegt die geschätzte Wirkung unter 1 (B = 0,89
bei σ = 0,1, 0,29 bei σ = 2) und desto schlechter wird die Regel. **Mehr Daten helfen dann nicht:** Von 1 000 auf 16 000 Schritte bewegt sich der Median bei σ = 1 nur von 1,481 auf 1,469.
Ohne Sättigung liegt dasselbe Modell bei denselben Würfen nach 1 000 Schritten bei J/J* 1,000 (σ = 1).

## Ehrliche Grenzen

- Drei Strecken (eine Abweichung, ein Wagen, zwei Wagen) mit bekannten Kosten; bis auf den Gegenfall alle linear. Q und R werden nicht geschätzt.
- Die Kosten während des Datensammelns zählen nicht mit; kräftiges Würfeln macht sie höher.
- Die Schrittzahlen hängen an der Schwelle q90 ≤ 1,02. Bei der lockereren Schwelle 1,10 liegt REINFORCE am Wagen schon mit 1 000 Schritten nahe daran (32 Läufe,
  für 1 000 Schritte abgestimmte Einstellung: q90 1,07 bis 1,13 über die Zufalls-Seeds 1000 bis 5000).
- σ = 2 ist der größte Wert des Reglers, nicht ein gefundenes Optimum.
- Stellgrenze und Sättigung sind nur am Wagen gemessen, die Sättigung nur in der Form u / √(1 + u²).
- REINFORCE ist je Budget auf eigenen Zufalls-Seeds abgestimmt; andere Abstimmungen können andere Zahlen geben.
- Tu und Recht sowie Mania, Guy und Recht wurden nur in Teilen gelesen (Abschnitte 1 bis 3, bei Mania u. a. zusätzlich der dritte Teil von Abschnitt 4).

## Befunde und Korrekturen

Gegenüber einer ersten, gröberen Messung:

- Der Kritiker braucht am Wagen nicht rund 30 Schritte für jede Würfelstreuung: auf denselben Daten sind es 16 bis 20 bei σ = 2 und 32 bis 40 bei σ = 1 (fünf Zufalls-Seeds). Mit
  Fit alle 10 Schritte war die Zahl an einem einzelnen Seed festgemacht und bei σ = 1 nicht robust.
- REINFORCE erreicht q90 ≤ 1,02 am Wagen ab 10 000 Schritten, nicht erst ab 12 000, und mit der für 4 000 Schritte abgestimmten Einstellung bei den drei geprüften Seeds nicht bis 16 000.
- An der Stellgrenze wird jetzt jede Regel mit denselben Würfen gegen die Gitterregel gerechnet. Bei Grenze 0,2 liegt die geklemmte Regel des richtigen Modells bei 2,72 statt 3,23, mit
  angelegtem u bei 2,57 bis 2,66 statt 2,20 und mit befohlenem u bei 1,20 bis 1,42 statt 1,13.

Die alten Vergleichswerte in dieser Liste (rund 30, ab 12 000, 3,23, 2,20 und 1,13) stammen aus jener ersten Messung; die Tests rechnen sie nicht nach.

## Tests

187 Tests in `tests/`:

- **Orakel mit anderem Rechenweg:** die Regel aus dem geschätzten Modell gegen eine eigene Rückwärtsrechnung; kleinste Quadrate gegen die Normalengleichungen mit Brüchen; ohne Störung ist
  das Modell nach n + m Schritten genau; J(K) gegen eine lange Rückwärtsrechnung; die Gitterregel ohne wirksame Grenze gegen die Formel.
- **Handbeispiele** als Rechnung nachvollzogen.
- **Gleichheit mit dem Messkern:** die Simulation vieler Regeln ist bitgleich zur Simulation einer einzelnen; REINFORCE ohne Sättigung gibt dieselben Zahlen wie der Code der Reihe.
- **Zahlen dieser README:** `tests/test_claims.py` hält die Befunde gegen die gespeicherten Messungen oder rechnet sie nach; `tests/test_daten.py` rechnet einzelne Zellen der Datei neu.
  `python tools/mdl_erzeugen.py --check` rechnet alle gespeicherten Werte nach (rund eine halbe Stunde).
- Dazu Verdikte, Presets, Layout und die App im AppTest.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `mdl_welt.py`, `mdl_verfahren.py`, `mdl_rng.py` | Strecken, Riccati, Lernverfahren, Zufallszahlen (aus dem Messkern der Reihe) |
| `mdl_lspi.py` | Kritiker auf denselben Daten wie die Modellschätzung |
| `mdl_antrieb.py` | sättigender Antrieb, beste lineare Regel |
| `mdl_evaluation.py` | Rechnungen der Seite und Verdikte |
| `mdl_constants.py`, `mdl_presets.py`, `mdl_layout.py`, `mdl_visualization.py`, `mdl_pdf_export.py` | Regler, Presets, Kopf, Diagramme, PDF |
| `mdl_daten.json`, `tools/mdl_erzeugen.py` | vorgerechnete Messungen und ihr Erzeuger mit `--check` |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `tests/` | Handwerte, Orakel, Verdikte, Presets, Layout, AppTest, Zahlen der README |

## Bewusst nicht enthalten

- Modelle mit passender nichtlinearer Form (sättigender Antrieb, Reibung).
- Schätzen der Kostenmatrizen Q und R.
- Regelung mit Nebenbedingungen (Stellgrenze in der Rechnung), Kalman-Filter bei unvollständiger Messung.
- Tiefe Netze, DDPG, TD3 und SAC.

## Abgrenzung

- [`lqr-riccati-demo`](https://sebastianhanisch-lqr-riccati-demo.streamlit.app/): dort ist das Modell bekannt und die Riccati-Rechnung das Thema. Hier wird A und B aus Daten geschätzt und die Rechnung nur benutzt.
- [`preis-lernen-demo`](https://sebastianhanisch-preis-lernen-demo.streamlit.app/): ebenfalls „schätzen, dann optimieren“ für einen Preis, mit dem Problem fehlender Anregung.
- In der Reihe: „Ein Kritiker liefert die Richtung“ vergleicht den Kritiker mit REINFORCE.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12804
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
