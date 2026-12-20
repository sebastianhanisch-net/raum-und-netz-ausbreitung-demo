"""Konstanten: Regler-Grenzen, feste Annahmen, Farben, Kostenmodell, Zufalls-Seeds der eingefrorenen Messungen und Presets."""

# ---------------------------------------------------------------- Gitter (Experimente 1 und 2)
L_LIVE = (16, 24, 32, 48, 64)        # live gerechnet (Kostenzähler entscheidet im Einzelfall)
L_FROZEN = (128, 256)                # nur eingefrorene Messung (Messung dieser README, data/rna_tables.json)
L_OPTIONEN = L_LIVE + L_FROZEN
ARTEN = (4, 8)                       # Nachbarschaft: 4er (Grad 4) oder 8er (Grad 8)
L_FROZEN_JE_ART = {4: (32, 64, 128, 256), 8: (32, 64, 128)}   # Größen, die die Tabelle je Nachbarschaft enthält
PCTS = (1, 5, 20, 50)                # Ausbruchsdefinitionen θ in Prozent von N
THETA_MIN_KNOTEN = 10                # θ N unter 10 Knoten ist kein sinnvoller Ausbruch (Regler θ gesperrt)
NIVEAUS = (0.05, 0.25, 0.5)          # Niveau von P_θ(T), bei dem Schwelle (0,5) bzw. Einsatz (0,05) gelesen wird
NT_LIVE = 16                         # Zahl der T-Werte einer Live-Reihe (gleichmäßig im gewählten Bereich)
T_SLIDER = (0.05, 0.95, 0.005)       # Reglergrenzen T (min, max, Schritt)
REAL_MIN, REAL_MAX, REAL_STEP = 10, 100, 10
DEFAULT_REAL = 50

# ---------------------------------------------------------------- Netze (Experimente 3 bis 5)
NETZ_N_LIVE = (500, 1000, 2000)
NETZ_N_OPTIONEN = NETZ_N_LIVE + (10000,)
MITTELGRAD = 8                       # ⟨k⟩ = 8 fest (nur dafür gemessen); BA: m = 4
BA_M = 4
BA_N_REIHE = (1000, 3000, 10000, 30000, 100000)     # eingefrorene BA-Reihe über N (Experiment 4)
C_MIN, C_MAX, DEFAULT_C = 3, 16, 8   # Mittelgrad des Gegenfalls (Experiment 5)
BETA = (0.05, 2.0, 0.05)
GAMMA = (0.1, 2.0, 0.1)

# ---------------------------------------------------------------- Kostenzähler (Planungsgröße, Messbericht in README und tools/rna_kosten.py)
LIVE_BUDGET_S = 2.0                  # höchstens 2 s lokal je Klick (Annahme: Cloud ist 3- bis 5-mal langsamer, ungemessen)
KOSTEN_MS_JE_LAUF = 0.6              # ms je Clusterlauf (Realisierung und T)
KOSTEN_US_JE_MUENZE = 0.12           # µs je Münze
KOSTEN_GRAPH_US_JE_KANTE = {"reg": 55.0, "gnp": 40.0, "ba": 15.0}   # µs je Kante, um das Netz zu erzeugen (Planungsgröße; allein gemessen sind es bei regulär 111 bis 136 µs, die Gesamtzeit trifft der Zähler trotzdem, siehe README Rechenzeit)

# ---------------------------------------------------------------- Zufalls-Seeds
SEED_MAX, DEFAULT_SEED = 999999, 35  # Zufalls-Seed der Live-Läufe („Abstimmen“); die eingefrorenen Messungen haben eigene Zufalls-Seeds („Messen“)
SEED_MESSEN_GITTER = 0x2B7E151628AED2A6
SEED_MESSEN_NETZ_10K = 0x6A09E667F3BCC908
SEED_MESSEN_NETZ_1K = 0xBB67AE8584CAA73B
SEED_MESSEN_BA_N = 0x3C6EF372FE94F82B
TABELLE_PFAD = "data/rna_tables.json"

# ---------------------------------------------------------------- Farben
COLOR_MESSUNG = "#2F6B65"
COLOR_GLEICHUNG = "#c0392b"
COLOR_FORMEL = "#4c78a8"
COLOR_BEDINGT = "#e08a1e"
COLOR_GRAU = "rgba(150,150,150,0.55)"
COLORS_THETA = {1: "#9ecae1", 5: "#2F6B65", 20: "#e08a1e", 50: "#8e44ad"}
COLORS_TYP = {"reg": "#2F6B65", "gnp": "#4c78a8", "ba": "#c0392b"}

# ---------------------------------------------------------------- Standardwerte der Regler (Name der Regler-Schlüssel siehe rna_presets.SETTING_SPECS)
DEFAULTS = {
    "l": 64, "nb": 4, "th": 5, "nv": 0.5, "tlo": 0.40, "thi": 0.55, "gr": DEFAULT_REAL, "te": 0.52,
    "nt": "reg", "nn": 1000, "ntlo": 0.10, "nthi": 0.22, "nr": DEFAULT_REAL,
    "c": DEFAULT_C, "be": 0.2, "ga": 1.0, "seed": DEFAULT_SEED,
}


def _preset(**aenderungen):
    p = dict(DEFAULTS)
    p.update(aenderungen)
    return p


# Jedes Preset nennt JEDEN Regler (Playbook: ein Preset setzt jeden Regler); die Verdikt-Zeilen je Preset prüft tests/test_verdicts.py.
PRESETS = {
    "Gitter 4er, L = 64 (live)": _preset(),
    "Gitter 4er, L = 256 (eingefroren)": _preset(l=256, tlo=0.44, thi=0.52, te=0.52, gr=100),
    "Gitter 8er, L = 48 (live)": _preset(l=48, nb=8, tlo=0.15, thi=0.30, te=0.25),
    "Netz regulär, N = 1000 (live)": _preset(l=32),   # l = 32 trennt dieses Preset von der Voreinstellung (sonst wäre es nie hervorgehoben)
    "Netz Barabási-Albert, N = 1000 (live)": _preset(l=32, nt="ba", ntlo=0.05, nthi=0.15),
    "Gegenfall: G(n,p), c = 8": _preset(l=32, nt="gnp", ntlo=0.09, nthi=0.21, c=8, be=0.2, ga=1.0),
}
# Die Zahlen in den Hilfetexten prüft tests/test_claims.py (Live-Läufe mit dem Zufalls-Seed der Voreinstellung, eingefrorene Messung).
PRESET_HELP = {
    "Gitter 4er, L = 64 (live)": "4er-Torus 64 × 64, T von 0,40 bis 0,55 in 16 Schritten, 50 Realisierungen je T: die vier Definitionen von „Ausbruch“ geben vier Schwellen zwischen 0,44 und 0,50 (Gleichung: 0,25).",
    "Gitter 4er, L = 256 (eingefroren)": "4er-Torus 256 × 256, eingefrorene Messung (100 Realisierungen je T): die vier Definitionen liegen enger beieinander (Spannweite 0,015 statt 0,053 bei L = 64).",
    "Gitter 8er, L = 48 (live)": "8er-Torus 48 × 48 (Grad 8): die Gleichung sagt T = 0,125, das Gitter kippt je nach Definition von „Ausbruch“ erst bei 0,21 bis 0,25.",
    "Netz regulär, N = 1000 (live)": "Zufällig reguläres Netz mit Grad 8 und 1000 Knoten: der Einsatz liegt bei etwa 0,13 (Gleichung 0,128, Perkolationsformel 0,146).",
    "Netz Barabási-Albert, N = 1000 (live)": "Barabási-Albert-Netz mit Mittelgrad 8 und 1000 Knoten: einzelne Knoten mit sehr hohem Grad, der Einsatz liegt bei etwa 0,07 statt bei 0,129 (Gleichung).",
    "Gegenfall: G(n,p), c = 8": "Zufallsgraph G(n,p) mit Mittelgrad 8: Formel und Gleichung sind gleich; die Verwechslung R0 = β⟨k⟩ gibt 0,642 statt 0,454.",
}
