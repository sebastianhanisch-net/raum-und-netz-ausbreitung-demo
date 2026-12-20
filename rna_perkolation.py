"""SIR mit einmaliger Weitergabe (Münzmodell) = ungerichtete Bond-Perkolation: Messreihen über T, Niveau-Kreuzungen (Schwelle, Einsatz) und der Kostenzähler.

Modell: ein zufälliger Anfangsknoten; jeder Infizierte gibt jedem Nachbarn einmal mit Wahrscheinlichkeit T weiter und genest, jede Kante unabhängig. Die Endgröße
ist der Cluster des Anfangsknotens im Graphen der offenen Kanten (Handbeispiel in den Tests: 3 x 3-Torus, alle 2^18 Belegungen). Keine Zeitachse.

Zähleinheiten: Realisierung (ein Satz Münzen für alle Kanten); die Erwartung über den Anfangsknoten wird exakt aus den Clustergrößen s gerechnet:
P_θ = Summe der s mit s >= θ N, geteilt durch N; unbedingte mittlere Endgröße = Summe s² / N²; bedingte (nur Cluster >= θ N) = Summe der s² mit s >= θ N, geteilt
durch N² und durch P_θ. „Kein Ausbruch“ (P_θ = 0 in allen Realisierungen) hat keine bedingte Endgröße (nan), nicht 0."""

import math
from dataclasses import dataclass

import numpy as np

import rna_constants as C
from rna_cluster import clustergroessen
from rna_strom import uniform


# ---------------------------------------------------------------- Schwellenwerte in Knoten
def knoten_schwelle(pct: int, N: int) -> int:
    """θ N als ganze Knotenzahl (aufgerundet, mindestens 1): ein Cluster zählt als Ausbruch, wenn er so viele Knoten hat. Ganzzahlig gerechnet, kein Gleitkommavergleich."""
    return max(1, -(-int(pct) * int(N) // 100))


def theta_knoten_zeile(N: int, pcts=C.PCTS):
    return {int(p): knoten_schwelle(p, N) for p in pcts}


# ---------------------------------------------------------------- eine Realisierung
def muenzen(seed: int, real: int, M: int):
    """Die M Zufallszahlen der Realisierung `real` (Zähler real * M + 1 bis (real + 1) * M); offen ist eine Kante, wenn ihre Zahl unter T liegt."""
    return uniform(seed, real * np.int64(M) + np.arange(M, dtype=np.int64) + 1)


def realisierung_groessen(a, b, N: int, u, T: float):
    """Clustergrößen für die offenen Kanten (u < T)."""
    offen = u < T
    return clustergroessen(a[offen], b[offen], N)


def kennzahlen(sizes, N: int, pcts=C.PCTS):
    """Aus den Clustergrößen einer Realisierung: (P_θ je θ, unbedingte Endgröße, Zähler der bedingten je θ)."""
    s = np.asarray(sizes, dtype=np.int64)
    s2 = s * s
    p = np.empty(len(pcts))
    z = np.empty(len(pcts))
    for j, pct in enumerate(pcts):
        m = s >= knoten_schwelle(pct, N)
        p[j] = float(s[m].sum()) / N
        z[j] = float(s2[m].sum()) / (float(N) * N)
    return p, float(s2.sum()) / (float(N) * N), z


@dataclass(frozen=True)
class Reihe:
    """Messreihe über T: Mittel über `real` Realisierungen je T (Spalten = Ausbruchsdefinitionen `pcts`)."""

    N: int
    M: int
    real: int
    Ts: tuple
    pcts: tuple
    p: np.ndarray         # (nT, nθ) Mittel von P_θ
    se: np.ndarray        # (nT, nθ) Standardfehler von P_θ aus den Realisierungen (nan bei real = 1)
    mittel: np.ndarray    # (nT,) unbedingte mittlere Endgröße (Anteil von N)
    zaehler: np.ndarray   # (nT, nθ) Mittel von Summe s² (s >= θ N) / N²

    def bedingt(self, pct: int):
        """Bedingte mittlere Endgröße je T für die Definition `pct` (nan, wo kein Ausbruch vorkam)."""
        j = self.pcts.index(pct)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.p[:, j] > 0.0, self.zaehler[:, j] / self.p[:, j], np.nan)

    def spalte(self, pct: int):
        return self.p[:, self.pcts.index(pct)]

    @property
    def muenzen_gesamt(self) -> int:
        return self.real * self.M


def messreihe(a, b, N: int, Ts, real: int, seed: int, pcts=C.PCTS) -> Reihe:
    """Alle T aus `Ts` mit denselben `real` Münzsätzen (gemeinsame Zufallszahlen: P_θ wächst mit T); Zufalls-Seed `seed`."""
    if real < 1:
        raise ValueError("mindestens eine Realisierung")
    Ts = tuple(float(t) for t in Ts)
    nT, nθ = len(Ts), len(pcts)
    M = len(a)
    summe = np.zeros((nT, nθ))
    summe2 = np.zeros((nT, nθ))
    mittel = np.zeros(nT)
    zaehler = np.zeros((nT, nθ))
    for r in range(real):
        u = muenzen(seed, r, M)
        for j, T in enumerate(Ts):
            p, m, z = kennzahlen(realisierung_groessen(a, b, N, u, T), N, pcts)
            summe[j] += p
            summe2[j] += p * p
            mittel[j] += m
            zaehler[j] += z
    p_mittel = summe / real
    if real > 1:
        var = np.maximum(summe2 - real * p_mittel * p_mittel, 0.0) / (real - 1)
        se = np.sqrt(var / real)
    else:
        se = np.full((nT, nθ), np.nan)
    return Reihe(N, M, real, Ts, tuple(pcts), p_mittel, se, mittel / real, zaehler / real)


# ---------------------------------------------------------------- Kreuzung eines Niveaus
@dataclass(frozen=True)
class Kreuzung:
    t: float       # Kreuzungsstelle (linear interpoliert) oder nan
    se: float      # Standardfehler der Stelle aus den Standardfehlern der beiden Rasterpunkte und der Steigung (nan, wenn unbekannt)
    status: str    # "ok", "schon_darueber" (P liegt im ersten Rasterpunkt schon auf oder über dem Niveau), "nie" (Niveau wird im Bereich nicht erreicht)


def kreuzung(Ts, P, niveau: float, se=None) -> Kreuzung:
    """Erste Aufwärts-Kreuzung von P(T) durch `niveau`, linear zwischen den Rasterpunkten; der Raster-Rundungsfehler (konvexe Kurve: zu früh) steht in den Tests."""
    Ts = np.asarray(Ts, dtype=float)
    P = np.asarray(P, dtype=float)
    if Ts.size == 0:
        return Kreuzung(math.nan, math.nan, "nie")
    if P[0] >= niveau:
        return Kreuzung(math.nan, math.nan, "schon_darueber")
    for j in range(1, len(Ts)):
        if P[j - 1] < niveau <= P[j]:
            w = (niveau - P[j - 1]) / (P[j] - P[j - 1])
            t = float(Ts[j - 1] + w * (Ts[j] - Ts[j - 1]))
            f = math.nan
            if se is not None:
                steigung = (P[j] - P[j - 1]) / (Ts[j] - Ts[j - 1])
                f = float(math.sqrt((1 - w) ** 2 * se[j - 1] ** 2 + w ** 2 * se[j] ** 2) / steigung)
            return Kreuzung(t, f, "ok")
    return Kreuzung(math.nan, math.nan, "nie")


def schwellen(reihe: Reihe, niveau: float):
    """Kreuzungen des Niveaus für jede Ausbruchsdefinition: {pct: Kreuzung}."""
    return {pct: kreuzung(reihe.Ts, reihe.p[:, j], niveau, reihe.se[:, j]) for j, pct in enumerate(reihe.pcts)}


def spannweite(kreuzungen) -> float:
    """Größte minus kleinste Kreuzungsstelle über die Definitionen; nan, wenn eine fehlt."""
    ts = [k.t for k in kreuzungen.values()]
    if not ts or any(math.isnan(t) for t in ts):
        return math.nan
    return max(ts) - min(ts)


# ---------------------------------------------------------------- Kosten
def schaetze_sekunden(laeufe: int, muenzen_gesamt: int, graph_kanten: int = 0, graph_typ: str | None = None) -> float:
    """Planungsgröße für die lokale Rechenzeit: 0,6 ms je Clusterlauf plus 0,12 µs je Münze (Kostenmodell des Messberichts, nicht gemessen für diesen Lauf),
    bei Netzen dazu die Zeit, den Graphen zu erzeugen. `laeufe` = Zahl der Clusterläufe (Realisierungen mal T-Werte), `muenzen_gesamt` = Clusterläufe mal Kanten."""
    t = C.KOSTEN_MS_JE_LAUF * 1e-3 * laeufe + C.KOSTEN_US_JE_MUENZE * 1e-6 * muenzen_gesamt
    if graph_typ is not None:
        t += C.KOSTEN_GRAPH_US_JE_KANTE[graph_typ] * 1e-6 * graph_kanten
    return t


def kosten_reihe(M: int, nT: int, real: int, graph_typ: str | None = None) -> float:
    """Geschätzte Sekunden einer Messreihe mit M Kanten, nT Werten von T und `real` Realisierungen."""
    laeufe = nT * real
    return schaetze_sekunden(laeufe, laeufe * M, M if graph_typ else 0, graph_typ)


def erlaubt(M: int, nT: int, real: int, graph_typ: str | None = None) -> bool:
    """Passt der Lauf in das Live-Budget (höchstens C.LIVE_BUDGET_S Sekunden lokal)?"""
    return kosten_reihe(M, nT, real, graph_typ) <= C.LIVE_BUDGET_S
