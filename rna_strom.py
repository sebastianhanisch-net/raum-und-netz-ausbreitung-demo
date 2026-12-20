"""Zählerbasierte Zufallszahlen (SplitMix64, vektorisiert) und Seed-Ableitung.

Die k-te Zahl `uniform(seed, k)` (k ab 1) ist genau die k-te Ausgabe von `rna_rng.SplitMix64(seed)`: Ganzzahlarithmetik modulo 2^64, auf jeder
Plattform bitgleich. Eine Münze der Perkolation ist der Vergleich `uniform(...) < T`; es gibt kein `exp` und kein `log` in der Kette der Münzen.
Der Zähler einer Kante in Realisierung r ist `r * M + m + 1` (M Kanten, m Kantennummer): die Zählerbereiche verschiedener Realisierungen
überlappen nicht, und derselbe Zufalls-Seed gibt für jedes T dieselben Zahlen (monotone Kopplung: ein größeres T öffnet nur mehr Kanten)."""

import numpy as np

MASK = (1 << 64) - 1
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def mix64(z):
    """Mischfunktion von SplitMix64 (elementweise, uint64, Überlauf gewollt)."""
    z = np.asarray(z, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))


def uniform(seed: int, counter):
    """Gleichverteilt in [0, 1) mit 53 Bit; `counter` ab 1 (Zahl oder Feld ganzer Zahlen)."""
    c = np.asarray(counter, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK) + c * GOLDEN
    return (mix64(z) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def ableiten(basis: int, *teile: int) -> int:
    """Leitet aus einem Zufalls-Seed und ganzen Zahlen einen neuen Zufalls-Seed ab (Graph, Münzen, Wiederholung bekommen getrennte Ströme)."""
    h = _next_u64(basis & MASK)
    for t in teile:
        h = _next_u64((h ^ ((int(t) * 0x9E3779B97F4A7C15) & MASK)) & MASK)
    return h


def _next_u64(state: int) -> int:
    state = (state + 0x9E3779B97F4A7C15) & MASK
    z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)
