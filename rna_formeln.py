"""Formeln: Gleichung für den Mittelwert, Perkolationsformel des Konfigurationsmodells, Schwellen aus den Gradmomenten.

* Gleichung für den Mittelwert: r = 1 - exp(-R0 r) mit R0 = <k> T (jeder trifft jeden gleich oft); größte Lösung.
* Perkolationsformel (Konfigurationsmodell, unendlich, baumartig; Newman 2002, arXiv cond-mat/0205009): v = 1 - T + T G1(v), S = 1 - G0(v), G0(x) = sum p_k x^k,
  G1(x) = sum k p_k x^(k-1) / <k>. Schwelle T_c = <k> / (<k²> - <k>) = 1 / (kappa - 1) mit kappa = <k²> / <k>.
* Nicht verwechseln mit der SIS-Schwelle <k> / <k²>: für Poisson-Grade 1/(c + 1) gegen 1/c."""

import math

import numpy as np


# ---------------------------------------------------------------- Gleichung für den Mittelwert
def gleichung(R0: float) -> float:
    """Größte Lösung von r = 1 - exp(-R0 r): 0 für R0 <= 1, sonst die positive Lösung (Bisektion auf h(r) = 1 - exp(-R0 r) - r)."""
    if R0 <= 1.0:
        return 0.0
    lo = min(1e-12, 0.5 * (R0 - 1.0) / (R0 * R0))
    hi = 1.0
    for _ in range(200):
        mitte = 0.5 * (lo + hi)
        if -math.expm1(-R0 * mitte) - mitte > 0.0:
            lo = mitte
        else:
            hi = mitte
    return 0.5 * (lo + hi)


def gleichung_T_bei_niveau(k1: float, niveau: float) -> float:
    """T, bei dem die Gleichung (R0 = k1 T) das Niveau erreicht: aus r = 1 - exp(-R0 r) folgt R0 = -ln(1 - r) / r, also T = -ln(1 - r) / (r k1) (geschlossen)."""
    if not 0.0 < niveau < 1.0:
        raise ValueError("Niveau zwischen 0 und 1")
    return -math.log1p(-niveau) / (niveau * k1)


# ---------------------------------------------------------------- Gradverteilungen
def gradverteilung_aus_graden(deg):
    """p_k = Anteil der Knoten mit Grad k (Feld der Länge max + 1)."""
    deg = np.asarray(deg, dtype=np.int64)
    return np.bincount(deg, minlength=int(deg.max()) + 1) / float(deg.size)


def gradverteilung_regulaer(k: int):
    pk = np.zeros(k + 1)
    pk[k] = 1.0
    return pk


def gradverteilung_poisson(c: float):
    """Poisson mit Mittel c, abgeschnitten bei k_max = c + 14 sqrt(c) + 30 (Rest unter 1e-15)."""
    kmax = int(c + 14.0 * math.sqrt(c) + 30)
    k = np.arange(kmax + 1)
    logp = -c + k * math.log(c) - np.array([math.lgamma(x + 1.0) for x in k])
    return np.exp(logp)


def gradverteilung_zwei_grade(c: int):
    """Zwei-Grade-Netz: Grad c - 2 mit Wahrscheinlichkeit 2/3, Grad c + 4 mit 1/3; <k> = c, <k²> = c² + 8 (Poisson: c² + c)."""
    if c < 3:
        raise ValueError("Zwei-Grade-Netz braucht c >= 3")
    pk = np.zeros(c + 5)
    pk[c - 2] = 2.0 / 3.0
    pk[c + 4] = 1.0 / 3.0
    return pk


def momente(pk):
    """(<k>, <k²>) aus einer Gradverteilung."""
    pk = np.asarray(pk, dtype=float)
    k = np.arange(pk.size, dtype=float)
    return float((k * pk).sum()), float((k * k * pk).sum())


# ---------------------------------------------------------------- Schwellen aus Momenten
def schwelle_mittelfeld(k1: float) -> float:
    """Schwelle der Gleichung: R0 = <k> T = 1."""
    return 1.0 / k1


def schwelle_baum(k1: float, k2: float) -> float:
    """Schwelle der Perkolationsformel: <k> / (<k²> - <k>) (1 oder größer: keine Ausbreitung bei irgendeinem T <= 1)."""
    if k2 <= k1:
        return math.inf
    return k1 / (k2 - k1)


def schwelle_sis(k1: float, k2: float) -> float:
    """SIS-Schwelle des heterogenen Mittelfelds <k> / <k²> (andere Aufgabe, hier nur zur Abgrenzung)."""
    return k1 / k2


def schwelle_gleich_mittelfeld(k1: float, k2: float, tol: float = 1e-12) -> bool:
    """Die Schwelle der Formel ist genau dann 1/<k>, wenn <k²> = <k>² + <k> (Poisson)."""
    return abs(k2 - (k1 * k1 + k1)) <= tol * max(1.0, k2)


# ---------------------------------------------------------------- Perkolationsformel
def _g0(pk, v: float) -> float:
    k = np.arange(pk.size)
    return float((pk * np.power(v, k)).sum())


def _g1(pk, v: float, k1: float) -> float:
    k = np.arange(1, pk.size)
    return float((k * pk[1:] * np.power(v, k - 1)).sum() / k1)


def formel_v(pk, T: float) -> float:
    """Kleinste Lösung v < 1 von v = 1 - T + T G1(v) (Wahrscheinlichkeit, dass eine Kante nicht in den Riesencluster führt); 1 bei T <= T_c."""
    pk = np.asarray(pk, dtype=float)
    k1, k2 = momente(pk)
    if T <= 0.0 or k1 <= 0.0 or T * (k2 / k1 - 1.0) <= 1.0:
        return 1.0

    def f(v):
        return 1.0 - T + T * _g1(pk, v, k1) - v

    lo, hi = 0.0, 1.0 - 1e-12
    if f(hi) >= 0.0:      # so nah an der Schwelle, dass die Wurzel von 1 nicht mehr zu trennen ist
        return 1.0
    for _ in range(200):
        mitte = 0.5 * (lo + hi)
        if f(mitte) > 0.0:
            lo = mitte
        else:
            hi = mitte
    return 0.5 * (lo + hi)


def formel_S(pk, T: float) -> float:
    """Endgröße des Riesenclusters nach der Perkolationsformel: S = 1 - G0(v)."""
    pk = np.asarray(pk, dtype=float)
    v = formel_v(pk, T)
    return 0.0 if v >= 1.0 else max(0.0, 1.0 - _g0(pk, v))


def formel_T_bei_niveau(pk, niveau: float) -> float:
    """T, bei dem die Formel S(T) das Niveau erreicht, ohne Raster: v aus G0(v) = 1 - niveau (Bisektion), dann T = (1 - v) / (1 - G1(v))."""
    pk = np.asarray(pk, dtype=float)
    k1, _ = momente(pk)
    if not 0.0 < niveau < 1.0:
        raise ValueError("Niveau zwischen 0 und 1")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mitte = 0.5 * (lo + hi)
        if _g0(pk, mitte) < 1.0 - niveau:
            lo = mitte
        else:
            hi = mitte
    v = 0.5 * (lo + hi)
    return (1.0 - v) / (1.0 - _g1(pk, v, k1))


# ---------------------------------------------------------------- Umrechnung
def T_aus_beta_gamma(beta: float, gamma: float) -> float:
    """Weitergabewahrscheinlichkeit T = beta / (beta + gamma) (Markov-SIR mit Rate beta und Genesungsrate gamma, auf der Kante)."""
    if beta < 0 or gamma <= 0:
        raise ValueError("beta >= 0 und gamma > 0")
    return beta / (beta + gamma)


def verwechslung_R0(k1: float, beta: float) -> float:
    """Die Verwechslung R0 = beta <k> statt <k> beta / (beta + gamma)."""
    return k1 * beta
