"""Messung auf einem Netz: ein Graph, eine Reihe über T, Einsatz und Formel (Perkolationsformel mit der gemessenen Gradverteilung des Graphen).

`netz_messung` ist die eine Funktion, die die App live ruft und die `tools/rna_make_tables.py` für die eingefrorenen Tabellen benutzt: gleiche Eingabe, gleiche Zahlen.
Einsatz = T mit P_5 %(T) = 0,05 (zweites Niveau 0,25); Formel-Einsatz ohne Raster (Wurzel); T_het = Schwelle der Formel für diese Gradverteilung (unendliches Netz,
keine Aussage über N -> unendlich)."""

import math
from dataclasses import dataclass

import numpy as np

import rna_constants as C
import rna_formeln as F
import rna_netz as Nz
import rna_perkolation as P
from rna_strom import ableiten

TYP_CODE = {"reg": 1, "gnp": 2, "ba": 3}
THETA_NETZ = 5            # Ausbruch im Netz: Cluster mit mindestens 5 % der Knoten


@dataclass(frozen=True)
class NetzMessung:
    typ: str
    N: int
    k1: float
    k2: float
    t_het: float          # <k> / (<k²> - <k>) dieses Graphen
    Ts: tuple
    P: np.ndarray         # gemessen: P(Cluster >= 5 % von N), Mittel über die Realisierungen
    se: np.ndarray
    S: np.ndarray         # Perkolationsformel mit der Gradverteilung des Graphen
    G: np.ndarray         # Gleichung für den Mittelwert (R0 = <k> T)
    einsatz: P.Kreuzung   # Niveau 0,05
    einsatz25: P.Kreuzung  # Niveau 0,25
    formel_einsatz: float
    formel_einsatz25: float
    gleichung_einsatz: float
    gleichung_einsatz25: float
    real: int
    kanten: int


def graph_seed(basis: int, typ: str, g: int) -> int:
    return ableiten(basis, 3, TYP_CODE[typ], g)


def muenz_seed(basis: int, typ: str, g: int) -> int:
    return ableiten(basis, 4, TYP_CODE[typ], g)


def netz_messung(typ: str, N: int, Ts, real: int, gseed: int, mseed: int, k: int = C.MITTELGRAD) -> NetzMessung:
    """Graph aus `gseed` erzeugen, `real` Münzsätze aus `mseed`, alle T aus `Ts`."""
    kanten = Nz.erzeuge(typ, N, gseed, k)
    a, b = kanten[:, 0], kanten[:, 1]
    deg = Nz.grade(kanten, N)
    k1, k2 = float(deg.mean()), float((deg.astype(float) ** 2).mean())
    pk = F.gradverteilung_aus_graden(deg)
    reihe = P.messreihe(a, b, N, Ts, real, mseed, pcts=(THETA_NETZ,))
    Pm, se = reihe.p[:, 0], reihe.se[:, 0]
    S = np.array([F.formel_S(pk, T) for T in reihe.Ts])
    G = np.array([F.gleichung(k1 * T) for T in reihe.Ts])
    return NetzMessung(
        typ, N, k1, k2, F.schwelle_baum(k1, k2), reihe.Ts, Pm, se, S, G,
        P.kreuzung(reihe.Ts, Pm, 0.05, se), P.kreuzung(reihe.Ts, Pm, 0.25, se),
        F.formel_T_bei_niveau(pk, 0.05), F.formel_T_bei_niveau(pk, 0.25),
        F.gleichung_T_bei_niveau(k1, 0.05), F.gleichung_T_bei_niveau(k1, 0.25),
        real, len(kanten),
    )


def t_gitter(lo: float, hi: float, n: int = C.NT_LIVE):
    """`n` gleichmäßig verteilte T-Werte von lo bis hi (auf 5 Stellen gerundet)."""
    if n < 2 or not hi > lo:
        raise ValueError("T-Bereich: hi > lo und mindestens zwei Werte")
    return tuple(float(x) for x in np.round(np.linspace(lo, hi, n), 5))


def zusammenfassung_graphen(messungen):
    """Mittel und Streuung zwischen Graphen (ddof = 1) von <k²>, T_het, Einsatz und Formel-Einsatz; nur Graphen mit gefundener Kreuzung."""
    def ms(x):
        x = np.array([v for v in x if not math.isnan(v)], dtype=float)
        return (float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else math.nan, int(x.size)) if x.size else (math.nan, math.nan, 0)

    return {
        "k2": ms([m.k2 for m in messungen]),
        "t_het": ms([m.t_het for m in messungen]),
        "einsatz": ms([m.einsatz.t for m in messungen]),
        "formel_einsatz": ms([m.formel_einsatz for m in messungen]),
        "einsatz25": ms([m.einsatz25.t for m in messungen]),
        "formel_einsatz25": ms([m.formel_einsatz25 for m in messungen]),
    }
