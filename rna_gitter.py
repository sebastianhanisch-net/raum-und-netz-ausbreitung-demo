"""Torus-Gitter: Kantenliste des L x L-Torus mit 4er- oder 8er-Nachbarschaft (ohne Rand, Kanten ungerichtet, jede einmal)."""

import numpy as np

# Halbe Nachbarschaft: jede ungerichtete Kante wird genau einmal als (Knoten, Knoten + Schritt) gezählt.
HALB_4 = ((0, 1), (1, 0))
HALB_8 = ((0, 1), (1, 0), (1, 1), (1, -1))


def torus_kanten(L: int, art: int):
    """Kanten (a, b) des L x L-Torus mit Nachbarschaft `art` (4 oder 8), Kante m = h * N + i gehört zu Knoten i und Richtung h.

    L >= 3 (bei L = 2 würden Kanten doppelt gezählt). Knotennummer = x * L + y. 4er: 2 L^2 Kanten, Grad 4; 8er: 4 L^2 Kanten, Grad 8
    (bei L = 3 ist der 8er-Torus der vollständige Graph K9)."""
    if art not in (4, 8):
        raise ValueError(f"Nachbarschaft {art} unbekannt (4 oder 8)")
    if L < 3:
        raise ValueError(f"L = {L}: der Torus braucht L >= 3")
    n = L * L
    x, y = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    i = np.arange(n, dtype=np.int64)
    halb = HALB_4 if art == 4 else HALB_8
    a = np.concatenate([i for _ in halb])
    b = np.concatenate([(((x + dx) % L) * L + (y + dy) % L).ravel() for dx, dy in halb]).astype(np.int64)
    return a, b


def kantenzahl(L: int, art: int) -> int:
    """Zahl der Kanten ohne sie zu bauen: 2 L^2 (4er) bzw. 4 L^2 (8er)."""
    return (art // 2) * L * L
