# Raum und Netz: die Schwelle verschiebt sich – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-raum-und-netz-ausbreitung-demo.streamlit.app/)**

Teil der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“, in der Reihe über die **Gleichung für den Mittelwert** und ihre Grenzen: die Demo prüft,
was von der Schwelle dieser Gleichung bleibt, wenn sich eine Ansteckung nicht gleichmäßig über alle ausbreitet, sondern nur zwischen **Nachbarn auf einem Gitter** oder in einem **Netz**.
Vorgänger in der Reihe sind die Demos zum gut durchmischten Fall und zum Aussterben am Anfang; auf diese Demo bauen die Paarnäherung und die Verfahrenswahl auf (Links folgen, sobald diese Demos
veröffentlicht sind).

## Warum dieses Problem

Die Gleichung für den Mittelwert ist eine einzige Kurve für den Anteil der Angesteckten, ganz ohne Zufall: **r = 1 − exp(−R0·r)** mit **R0 = ⟨k⟩·T** (⟨k⟩ der mittlere Grad, T die Wahrscheinlichkeit,
mit der ein Angesteckter einen Nachbarn ansteckt). Sie sagt eine Ausbreitung ab R0 = 1 voraus, also ab T = 1/⟨k⟩. Auf einem Gitter mit vier Nachbarn wären das 0,25. Gemessen kippt das Gitter bei dieser Größe erst
bei 0,38 bis 0,50, **je nachdem, was man „Ausbruch“ nennt** und wie groß das Gitter ist. Die Kernfrage der Demo: *Wo liegt die Schwelle wirklich, und woran hängt sie?*

## Modell

* **Ansteckung nach dem Münzmodell:** ein zufälliger Anfangsknoten ist angesteckt; jeder Angesteckte gibt die Ansteckung einmal mit Wahrscheinlichkeit T an jeden Nachbarn weiter und ist danach genesen, jede Kante
  entscheidet unabhängig. Das ist genau die **Bond-Perkolation**: die Endgröße ist der Cluster des Anfangsknotens im Graphen der offenen Kanten. Es gibt keine Zeitachse.
* **Ausbruch** heißt: Endgröße mindestens θ Prozent aller Knoten (θ = 1, 5, 20 oder 50 %). **Schwelle** ist das T, bei dem die Wahrscheinlichkeit eines Ausbruchs 0,5 erreicht, **Einsatz** das T bei 0,05; jede Zahl
  steht mit Niveau, θ, Größe (L oder N), Nachbarschaft oder Netztyp, Zahl der Realisierungen und Raster (lineare Interpolation zwischen den T-Werten).
* **Gitter:** Torus ohne Rand, 4 oder 8 Nachbarn. **Netze** mit mittlerem Grad 8: zufällig regulär (Kantentausch), Zufallsgraph G(n,p) nach Gilbert, Barabási-Albert mit m = 4 (eigene Erzeuger, `networkx` nur als Gegenprobe in den Tests).
* **Unendliches Quadratgitter:** mit 4 Nachbarn liegt die Schwelle der Bond-Perkolation genau bei 1/2 (Satz von Kesten, nach Duminil-Copin 2017, arXiv:1712.04651). Die unten gemessenen Schwellen gelten für endliche Tori mit dem jeweiligen Niveau, θ und L.
* **Perkolationsformel** (Konfigurationsmodell, unendlich, baumartig; Newman 2002): v = 1 − T + T·G1(v), S = 1 − G0(v); Schwelle ⟨k⟩/(⟨k²⟩ − ⟨k⟩). Sie ist genau dann 1/⟨k⟩, wenn ⟨k²⟩ = ⟨k⟩² + ⟨k⟩ (die Varianz des Grades gleich dem Mittel; Poisson ist ein Beispiel, das Zwei-Grade-Netz mit c = 8 ein anderes). Nicht zu
  verwechseln mit ⟨k⟩/⟨k²⟩, der SIS-Schwelle einer anderen Aufgabe. Newman (2002) ist in der arXiv-Fassung gelesen (cond-mat/0205009, Abschnitte II und III); Molloy und Reed (1995) ist nur zitiert, nicht gelesen.
* Die vollständige Formulierung steht im 📐-Expander der App.

## Methodik

* **Zufall:** SplitMix64 mit Zähler (`rna_rng.py` ist die unveränderte Kopie der Vorlage, `rna_strom.py` die Vektorfassung); die Münzen einer Realisierung sind `u < T`, mit **denselben** Zufallszahlen für jedes T. Dadurch
  wachsen P(Ausbruch) und die Endgröße je Realisierung mit T (Test `test_eigenschaften.py`), und die Messungen sind bitgleich reproduzierbar (der Test prüft eine Stichprobe, `--voll` alles). Kein `default_rng`.
* **Erwartung über den Anfangsknoten exakt:** aus den Clustergrößen s: P_θ = Σ s (s ≥ θN) / N, unbedingte mittlere Endgröße Σ s² / N², bedingte (nur Ausbrüche) Σ_{s≥θN} s² / N² / P_θ; ohne Ausbruch ist sie „nicht
  definiert“, nicht 0.
* **Clustergrößen** mit scipy (`connected_components`), Rückfall auf ein eigenes Union-Find; beide werden gegeneinander und gegen Breitensuche geprüft.
* **Live und eingefroren:** ein Kostenzähler (Planungsgröße, siehe Rechenzeit) entscheidet, ob ein Lauf live läuft; **L = 128 und 256 sowie Netze mit N = 10 000** stehen als eingefrorene Messung in `data/rna_tables.json`
  (Erzeuger `tools/rna_make_tables.py`, `--check` rechnet eine Stichprobe bitgleich nach, `--check --voll` alles). Die Zufalls-Seeds der Messungen sind von dem der Live-Läufe getrennt.
* **Wurzel statt Raster:** Einsatz und Schwelle der Formel sind exakte Wurzeln (Wurzelsuche), nicht auf einem Raster abgelesen; auf einem Raster von 0,01 liegt die Interpolation bei konvexer Kurve zu früh
  (regulär, Grad 8, Niveau 0,05: exakt 0,14562, Raster 0,01 gibt 0,14406, Raster 0,0025 gibt 0,14563; Test `test_handbeispiele.py`).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen kommen aus `data/rna_tables.json` (eingefrorene Messung, gerechnet mit `tools/rna_make_tables.py`) oder aus Live-Läufen mit dem Zufalls-Seed 35; `tools/rna_messbericht.py` druckt sie, `tests/test_claims.py` rechnet jede nach.
Die Messungen gelten für die genannten Modelle (Torus ohne Rand, Münzmodell, Mittelgrad 8 bei den Netzen), nicht für reale Seuchen, Wälder oder Netze.

| Frage | Befund | Beleg |
|---|---|---|
| Wo kippt der **4er-Torus** (Niveau 0,5)? Gleichung: 0,25 | Je Definition θ = 1 / 5 / 20 / 50 %: L = 32: 0,3831 / 0,4491 / 0,4743 / 0,4884; L = 64: 0,4422 / 0,4743 / 0,4866 / 0,4949; L = 128: 0,4716 / 0,4881 / 0,4950 / 0,4989; L = 256: 0,4865 / 0,4945 / 0,4977 / 0,5010 (800 / 400 / 200 / 100 Realisierungen je T, Raster 0,0025 bis 0,005) | `test_4er_schwelle_niveau_halb_je_definition` |
| Wie breit ist die Spannweite über die vier Definitionen? | 4er: 0,1053 / 0,0528 / 0,0274 / 0,0145 für L = 32 / 64 / 128 / 256, bei jeder Verdopplung von L etwa halbiert (Verhältnisse 1,99 / 1,93 / 1,88); 8er: 0,0560 / 0,0306 / 0,0153 für L = 32 / 64 / 128 | `test_4er_spannweite_niveau_halb`, `test_8er_spannweite_niveau_halb`, `test_spannweite_faellt_mit_l_und_halbiert_sich_etwa_bei_doppeltem_l` |
| Und beim **8er-Torus** (Gleichung: 0,125)? | θ = 5 / 20 / 50 %: L = 32: 0,2233 / 0,2376 / 0,2455; L = 64: 0,2372 / 0,2446 / 0,2497; L = 128: 0,2443 / 0,2476 / 0,2504 | `test_8er_schwelle_niveau_halb_fuer_5_20_50_prozent` |
| Hängt der **Einsatz** (Niveau 0,05) stärker an der Definition? | Ja: 4er, θ = 5 %: 0,3539 / 0,4184 / 0,4537 / 0,4734 für L = 32 / 64 / 128 / 256; Spannweite über alle vier θ bei L = 32 / 64 / 128 / 256: 0,2208 / 0,1315 / 0,0746 / 0,0431 (bei L = 32 liegt der Einsatz für θ = 1 % mit 0,2280 sogar unter 1/⟨k⟩ = 0,25; bei L = 256 etwa dreimal die Spannweite der Schwelle bei Niveau 0,5) | `test_4er_einsatz_niveau_005_bei_5_prozent`, `test_4er_einsatz_spannweite_ist_gut_zweieinhalbmal_so_gross_wie_die_schwelle_bei_l256` |
| Gibt es unterhalb der Schwelle einen Ausbruch? | 4er, L = 256, T = 0,30: P(Ausbruch) = 0 für alle vier θ in allen 100 Realisierungen, unbedingte mittlere Endgröße 0,0001; die Gleichung gibt dort 0,3137 | `test_l256_bei_t_030_kein_ausbruch_und_unbedingt_fast_null` |
| Liegt die Gleichung über oder unter dem Gitter? | Beides, je nach Maß: 4er, θ = 5 %, L = 64, 128, 256: gegen die bedingte Endgröße wechselt das Vorzeichen zwischen T = 0,525 und 0,530, gegen die unbedingte zwischen 0,575 und 0,580 (8er, L = 64: bedingt zwischen 0,280 und 0,285, unbedingt kein Wechsel im gemessenen Bereich). L = 256, T = 0,52: Gleichung 0,8173, bedingt 0,7964, unbedingt 0,6342; T = 0,60: Gleichung 0,8786, bedingt 0,9490, unbedingt 0,9006 | `test_vorzeichenwechsel_der_gleichung_gegen_das_gitter`, `test_l256_endgroesse_bei_t_052_und_060` |
| **Netze, N = 10 000** (Mittel über 10 / 10 / 20 Graphen, 100 Realisierungen je Graph und T, θ = 5 %): Einsatz, Perkolationsformel, Gleichung | regulär ⟨k²⟩ 64,0: 0,1449 / 0,1456 / 0,1282; G(n,p) ⟨k²⟩ 71,7: 0,1288 / 0,1286 / 0,1286; Barabási-Albert ⟨k²⟩ 184,3: 0,0692 / 0,0604 / 0,1283. Einsatz minus Formel: regulär −0,0007 (negativ in 9 von 10), G(n,p) +0,0002 (negativ in 6 von 10), BA +0,0088 (14,5 % der Formel, positiv in 20 von 20) | `test_netze_n_10000_einsatz_formel_gleichung`, `test_ba_einsatz_liegt_bei_n_10000_in_allen_20_graphen_ueber_der_formel_um_0_0088`, `test_regulaer_und_gnp_bei_n_10000_liegen_nahe_an_der_formel` |
| **Netze, N = 1000** (je 20 Graphen) | Einsatz minus Formel: regulär −0,0154 (−10,6 %), G(n,p) −0,0123 (−9,6 %), jeweils in 20 von 20 Graphen negativ; BA +0,0036 (+5,1 %), in 20 von 20 positiv | `test_netze_n_1000_einsatz_minus_formel` |
| Ist ein hohes ⟨k²⟩ ein Rezept für frühen Einsatz? | Nein, nur ein Befund über diese drei Verteilungen bei N = 10 000: ⟨k²⟩ 64 liegt über der Gleichung (später), 184,3 darunter (früher), Poisson (72) gleich (Abstand innerhalb von zwei Standardfehlern der Graphen). Bei BA fällt die Schwelle der Formel mit N viel schneller als der Einsatz (N = 10³ bis 10⁵: ⟨k²⟩ 140,9 bis 226,4, Schwelle der Formel 0,0600 bis 0,0366, Einsatz 0,0723 bis 0,0664; 4 / 4 / 4 / 2 / 2 Graphen; bei N ≥ 3·10⁴ nur zwei Graphen, die Abnahme des Einsatzes ist dort nur grob gemessen) | `test_hohes_zweites_moment_verschiebt_den_einsatz_nach_vorn_nur_bei_ba`, `test_ba_ueber_n_k2_waechst_t_het_faellt_einsatz_faellt_langsam` |
| Streuung zwischen BA-Graphen | N = 10 000, 20 Graphen mit ⟨k⟩ = 7,9968: Korrelation zwischen ⟨k²⟩ und Einsatz −0,699, Standardabweichung des Einsatzes 0,00088 | `test_pearson_k2_gegen_einsatz_bei_ba_n_10000_ist_negativ` |
| **Gegenfall:** wann genügt die Gleichung? | Mit Poisson-Graden (G(n,p)) ist die Perkolationsformel dieselbe Gleichung (größter Abstand unter 10⁻⁹ auf T = 0,01 bis 0,99, c = 5, 8, 16; Formel gegen Formel, keine Messung). c = 8, β = 0,2, γ = 1: T = β/(β+γ) = 0,1667, Endgröße 0,4544; die Verwechslung R0 = β⟨k⟩ = 1,6 gibt 0,6420. Regulär mit Grad 8 gibt 0,3470. Ein Zwei-Grade-Netz (Grade 6 und 12) hat dieselbe Schwelle 0,125, aber eine andere Kurve (größter Abstand zur Gleichung 0,0090 über T = 0,08 bis 0,78; nur als Formel gerechnet) | `test_poisson_formel_gleich_gleichung_auf_dem_ganzen_raster`, `test_gegenfall_c8_beta_02_gamma_1`, `test_zwei_grade_netz_gleiche_schwelle_wie_poisson_aber_andere_kurve_bis_0_009` |
| Handwerte | 3 × 3-Torus (4er, 18 Kanten), alle 2¹⁸ Belegungen aufgezählt: erwartete Endgröße bei T = ½ 483193/589824 = 0,8192; Münzmodell gegen Markov-SIR auf dem Baum mit Grad 4 bei T = ½: Ausbruchswahrscheinlichkeit 0,854 gegen 0,663; Dualität: das 3 × 3-Knotengitter ohne Rand verbindet oben und unten in 2752 von 4096 Belegungen (43/64, nicht 1/2; kein Torus-Wert) | `test_handbeispiele.py` |

## Presets (Live-Läufe mit dem Zufalls-Seed 35)

| Preset | Messung |
|---|---|
| Gitter 4er, L = 64 (live, 50 Realisierungen, T von 0,40 bis 0,55 in 16 Werten) | Schwelle θ = 1 / 5 / 20 / 50 %: 0,4426 / 0,4752 / 0,4878 / 0,4955 (eingefroren, 400 Realisierungen: 0,4422 / 0,4743 / 0,4866 / 0,4949) |
| Gitter 8er, L = 48 (live, 50 Realisierungen, T von 0,15 bis 0,30) | 0,2091 / 0,2323 / 0,2433 / 0,2489 |
| Netz regulär, N = 1000 (live, ein Graph, 50 Realisierungen) | Einsatz 0,1274, Formel 0,1456, Gleichung 0,1282 |
| Netz Barabási-Albert, N = 1000 (live) | Einsatz 0,0744, Formel 0,0716, Gleichung 0,1287 |
| Gegenfall G(n,p), c = 8 (live) | Einsatz 0,1152, Formel 0,1274, Gleichung 0,1273 |

(`test_live_gitter_preset_schwellen`, `test_live_netz_preset` in `tests/test_claims.py`; ein einzelner Live-Lauf streut um etwa einen Rasterschritt, die eingefrorenen Zeilen sind das belastbare Bild.)

## Ehrliche Grenzen

* **Nur Torus, kein freier Rand;** nur Mittelgrad 8 bei den Netzen; L = 256 mit nur 100 Realisierungen je T; **kein Finite-Size-Fit** (ein Exponent von 4/3 wäre Literatur, vor Veröffentlichung am Original zu prüfen, hier nicht gemessen).
* **Barabási-Albert ist kein Konfigurationsmodell:** die Perkolationsformel nimmt unabhängige Grade an; der Einsatz liegt bei BA 0,0088 (N = 10 000) über der Formel. Dass die Formel dort die Schwelle nicht trifft, ist ein Befund über diese Graphen, keine Regel.
* **Münzmodell, nicht Markov-SIR:** auf zufälligen, lokal baumartigen Netzen (Konfigurationsmodell, unendlich groß) stimmen mit T = β/(β+γ) die kritische Wahrscheinlichkeit und die Endgröße im Ausbruch überein (Literatur, hier nicht gemessen: Pastor-Satorras u. a. 2015, arXiv:1408.2701, mit Verweis auf Kenah und Robins), die Ausbruchswahrscheinlichkeit nicht (Baum mit Grad 4, T = ½: 0,854 gegen 0,663). Für das Gitter ist die gleiche Endgröße nicht belegt. Die Zeit fehlt ganz.
* **Eingefrorene Messung:** Mittel über wenige Graphen (10 bis 20, bei BA über N nur 2 bis 4); die Standardfehler der Kreuzungen sind in der Messung gespeichert und liegen bei den Torus-Kreuzungen (Niveau 0,5 und 0,05, alle Größen) zwischen 0,0002 und 0,0011.
* **Rasterartefakt:** die Interpolation auf einem groben T-Raster liegt bei konvexer Kurve zu früh; Live-Läufe haben 16 Werte von T im gewählten Bereich, also ein grobes Raster.
* **Niveau 0,5 ist für die Netze nicht gemessen** (nur 0,05 und 0,25).
* **Rechenzeit:** nur lokal gemessen; für die Streamlit Cloud ist der Faktor 3 bis 5 eine Annahme, ungemessen.
* **Keine Aussage über reale Seuchen, Wälder oder Netze:** Gitterzellen und Knoten sind ein Modell.

## Rechenzeit

Der Kostenzähler schätzt die lokale Zeit eines Live-Laufs als 0,6 ms je Clusterlauf plus 0,12 µs je Münze (plus die Zeit, ein Netz zu erzeugen) und lässt nur Läufe bis **2 s lokal** zu (Annahme: die Streamlit Cloud ist
3- bis 5-mal langsamer, also höchstens etwa 10 s; **auf der Cloud nicht gemessen**). Größere Fälle stehen als eingefrorene Messung da oder werden mit einem Hinweis abgelehnt. `tools/rna_kosten.py` misst gegen den Zähler
(16 Werte von T, ein Kern, `OMP_NUM_THREADS=1`, Rechner nicht still; Median aus 5 Wiederholungen, in Klammern das Maximum):

| Lauf | gemessen (Median, Maximum) | Zähler | erlaubt |
|---|---|---|---|
| Torus 4er, L = 64, 50 Realisierungen | 0,97 s (1,06) | 1,27 s | ja |
| Torus 4er, L = 64, 100 Realisierungen | 2,10 s (2,35) | 2,53 s | nein (eingefrorene Zelle) |
| Torus 4er, L = 48, 100 Realisierungen | 1,57 s (1,62) | 1,84 s | ja |
| Torus 8er, L = 48, 50 Realisierungen | 1,49 s (2,03) | 1,36 s | ja |
| Torus 8er, L = 64, 50 Realisierungen | 1,42 s (1,49) | 2,05 s | nein |
| Netz regulär, N = 2000, 50 Realisierungen (davon Graph erzeugen 1,09 s) | 1,72 s (3,33) | 1,69 s | ja |
| Netz G(n,p), N = 2000, 50 Realisierungen | 1,23 s (1,29) | 1,57 s | ja |
| Netz Barabási-Albert, N = 2000, 50 Realisierungen | 0,94 s (1,05) | 1,37 s | ja |

Der Zähler liegt in sechs der acht Zeilen über der Messung, in zwei Zeilen (8er, L = 48 und regulär, N = 2000) darunter; die Zeiten hängen von der Last des Rechners ab. Der größte Maximalwert (3,33 s) ist vermutlich ein Ausreißer (Last des Rechners, nicht untersucht). Kein Test hängt an einer Zeit.

## Verifikation

240 Tests (`pytest tests -q`, Laufzeit rund 110 s auf dem Entwicklungsrechner, Windows, ein Prozess, Messung 2026-12-20). Schichten:

* **Handwerte** (`tests/test_handbeispiele.py`, Rechenweg verschieden vom Kern): 3 × 3-Torus mit allen 2¹⁸ Belegungen (Endgrößenverteilung, Brüche), SIR-Kette gegen Perkolation in exakten Brüchen, Union-Find gegen Aufzählung,
  Reed-Frost auf K9 (der 8er-Torus mit L = 3), Schwellenformeln als Brüche, Gleichung gegen Iteration, Perkolationsformel gegen Iteration und Bisektion, Münzmodell gegen Markov-SIR (geschlossen, Quadratur, Verzweigungsprozess), Rasterartefakt, Dualität.
* **Orakel** (`tests/test_oracle_raum_und_netz_ausbreitung.py`): Clustergrößen scipy gegen Union-Find gegen Breitensuche gegen `networkx`; Torus-Kanten gegen `networkx.grid_2d_graph`; Erzeuger (regulär genau Grad k, G(n,p) gegen Binomial,
  BA m(N − m) Kanten und Gradmomente gegen `networkx`); Gleichung gegen `scipy.optimize.brentq`; Perkolationsformel gegen Simulation auf einem eigenen regulären Graphen.
* **Eigenschaften** (`tests/test_eigenschaften.py`): P(Ausbruch) wächst mit T und fällt mit θ je Realisierung, Münzen reproduzierbar, Kostenzähler monoton, Worst-Case am Reglermaximum mit Zeitlimit (ohne Zeitaussage).
* **Randfälle** (`tests/test_edge_cases.py`): L = 3, T = 0 und 1, kleine N, Netz ohne Kanten, θ = 100 %, θ·N unter 10, eine Realisierung, „nicht definiert“ statt 0.
* **Verdikte** als reine Funktionen mit Handzahlen (`tests/test_verdicts.py`), **Presets** (`tests/test_presets.py`), **Tabellen** (`tests/test_tables.py`: Monotonie, Zufalls-Seeds, Stichprobe bitgleich neu gerechnet),
  **Aussagen** (`tests/test_claims.py`), **Oberfläche** (AppTest: jeder Button, jeder Regler an seinen Grenzen; Layout, Footer, Laufzeit-Importe).
* Kein Test hängt an der Laufzeit. Mutationstests gab es nicht.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: fünf Experimente, Grenzen, Mathematik, PDF-Bericht |
| `data/rna_tables.json` | eingefrorene Messungen (Torus, Netze N = 10 000 und 1000, BA über N) |
| `requirements-dev.txt` | Laufzeit plus pytest und networkx (Gegenprobe) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `rna_cluster.py` | Clustergrößen: scipy, Rückfall Union-Find |
| `rna_constants.py` | Regler-Grenzen, Kostenmodell, Zufalls-Seeds, Farben, Presets |
| `rna_daten.py` | Zugriff auf `data/rna_tables.json` |
| `rna_evaluation.py` | Analysen der Experimente und alle Verdikte als reine Funktionen |
| `rna_formeln.py` | Gleichung für den Mittelwert, Gradverteilungen, Schwellen, Perkolationsformel |
| `rna_gitter.py` | Torus-Kanten (4er, 8er) |
| `rna_layout.py` | Fester Kopf (Stylesheet) |
| `rna_netz.py` | Netz-Erzeuger: zufällig regulär, G(n,p), Barabási-Albert |
| `rna_netzmessung.py` | Messreihe für ein Netz (Messung, Formel, Gleichung, Einsatz) |
| `rna_pdf_export.py` | PDF-Bericht (fpdf2, erst nach Klick) |
| `rna_perkolation.py` | Messreihe über T, Kreuzungen, Kostenzähler |
| `rna_presets.py` | Permalink (Begrenzen, Einrasten), Presets, Zufalls-Seed-Button |
| `rna_rng.py` | SplitMix64 (unveränderte Kopie der Vorlage) |
| `rna_strom.py` | zählerbasierte Vektorfassung der Zufallszahlen |
| `rna_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `tools/rna_kosten.py` | misst die Rechenzeit der Live-Läufe gegen den Kostenzähler |
| `tools/rna_make_tables.py` | erzeugt und prüft `data/rna_tables.json` |
| `tools/rna_messbericht.py` | druckt alle Zahlen dieser README |
| `tests/` | Handwerte, Orakel, Eigenschaften, Randfälle, Verdikte, Presets, Tabellen, Aussagen, Layout, AppTest, Footer, Laufzeit-Importe |

## Abgrenzung zu Nachbarn

* [kaskaden-demo](https://github.com/sebastian-hanisch/kaskaden-demo) rechnet SIR mit Genesungsrate auf kleinen Netzen (100 bis 289 Knoten) und liest die Schwelle aus einer Formel der SIS-Form ab; hier gilt das Münzmodell (Perkolationsformel), mit N bis 10 000 und 20 Graphen.
* [robustheit-demo](https://github.com/sebastian-hanisch/robustheit-demo) entfernt Knoten (Site-Perkolation), hier fallen Kanten aus (Bond-Perkolation); dort steht schon, dass die Schwelle am Kriterium hängt, hier kommen die Größenabhängigkeit und der Vergleich mit der Gleichung dazu.
* [zufallsgraph-demo](https://github.com/sebastian-hanisch/zufallsgraph-demo) erzeugt G(n,p) und prüft die Riesenkomponente gegen S = 1 − exp(−c·S); hier ist G(n,p) der Gegenfall, in dem die Gleichung genügt.
* Die Demos `perkolation-gitter-demo` (Spann-Schwelle auf dem Gitter), `kaskaden-erklaert`, `konfigurationsmodell-demo` (κ > 2) und `eindaemmung-demo` waren beim Bau nicht lokal vorhanden. Die Angaben zu allen Nachbarn stammen aus dem Plan und sind **vor Veröffentlichung gegenzulesen**.

## Bewusst nicht umgesetzt

* **Zeit:** keine Zeitachse, kein Markov-SIR; der Vergleich Münzmodell gegen Markov steht nur als Handwert (Baum mit Grad 4). Der Zeitverlauf gehört in die Demo zum gut durchmischten Fall und zur Paarnäherung.
* **Andere Mittelgrade als 8 bei den Netzen,** Torus mit Rand, Netze mit Clusterung oder Gradkorrelation, Finite-Size-Fit der Schwelle.
* **Zwei-Grade-Netz simuliert:** es steht nur als Formel da (die Schwelle gleicht der von Poisson bei c = 8, die Kurve nicht).
* **Niveau 0,5 für die Netze.**

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 9652
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy, SciPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
