"""Eigene Netzerzeuger (Zufallsquelle SplitMix64, kein networkx im Lauf): zufällig regulär, G(n,p) und Barabási-Albert.

Jeder Erzeuger gibt die Kanten als Feld der Form (M, 2) zurück (Knoten 0 bis N - 1, ungerichtet, jede Kante einmal, keine Schleifen, keine Mehrfachkanten).
Gleicher Zufalls-Seed, gleiches Netz."""

import numpy as np

from rna_rng import SplitMix64
from rna_strom import uniform

NETZ_TYPEN = ("reg", "gnp", "ba")
NETZ_NAMEN = {"reg": "zufällig regulär", "gnp": "G(n,p) (Zufallsgraph)", "ba": "Barabási-Albert"}


def regulaer(N: int, k: int, seed: int, tausch_je_kante: int = 10):
    """Zufällig reguläres Netz (jeder Knoten genau Grad k): Ringgitter, danach `tausch_je_kante` · M Versuche eines Kantentauschs (u,v),(x,y) -> (u,y),(x,v).

    Ein Tausch wird nur ausgeführt, wenn er weder Schleife noch Mehrfachkante erzeugt; der Grad bleibt dabei erhalten. Bei ungeradem k braucht der Ring
    eine gerade Knotenzahl (Durchmesser-Kanten kommen hinzu). N * k muss gerade sein, k < N."""
    if k < 0 or k >= N:
        raise ValueError(f"Grad k = {k} muss zwischen 0 und N - 1 = {N - 1} liegen")
    if (N * k) % 2:
        raise ValueError(f"N = {N} und k = {k}: N * k ist ungerade, es gibt kein k-reguläres Netz")
    adj = [set() for _ in range(N)]
    kanten = []

    def neu(i, j):
        adj[i].add(j)
        adj[j].add(i)
        kanten.append((i, j))

    for i in range(N):
        for d in range(1, k // 2 + 1):
            neu(i, (i + d) % N)
    if k % 2:
        for i in range(N // 2):
            neu(i, i + N // 2)
    M = len(kanten)
    rng = SplitMix64(seed)
    for _ in range(tausch_je_kante * M):
        if M < 2:
            break
        p, q = rng.below(M), rng.below(M)
        if p == q:
            continue
        (u, v), (x, y) = kanten[p], kanten[q]
        if rng.below(2):
            x, y = y, x
        if len({u, v, x, y}) < 4 or y in adj[u] or v in adj[x]:
            continue
        adj[u].discard(v)
        adj[v].discard(u)
        adj[x].discard(y)
        adj[y].discard(x)
        adj[u].add(y)
        adj[y].add(u)
        adj[x].add(v)
        adj[v].add(x)
        kanten[p], kanten[q] = (u, y), (x, v)
    return np.array(kanten, dtype=np.int64).reshape(-1, 2)


def gnp(N: int, c: float, seed: int):
    """G(n,p) nach Gilbert: jedes der N (N - 1) / 2 Knotenpaare ist mit Wahrscheinlichkeit p = c / (N - 1) eine Kante, unabhängig (Münze je Paar, zählerbasiert).

    Mittlerer Grad c (Erwartung, die Kantenzahl schwankt: Binomialverteilung)."""
    if N < 2:
        return np.zeros((0, 2), dtype=np.int64)
    p = min(1.0, max(0.0, c / (N - 1)))
    teile = []
    block = max(1, 2_000_000 // N)
    for r0 in range(0, N - 1, block):
        r1 = min(N - 1, r0 + block)
        i = np.arange(r0, r1, dtype=np.int64)[:, None]
        j = np.arange(N, dtype=np.int64)[None, :]
        paar = (j > i)
        u = uniform(seed, i * N + j + 1)
        m = paar & (u < p)
        ii, jj = np.nonzero(m)
        teile.append(np.stack([ii + r0, jj], axis=1))
    return np.concatenate(teile).astype(np.int64)


def barabasi_albert(N: int, m: int, seed: int):
    """Barabási-Albert (Erzeugung wie networkx): Start ist der Stern mit Mitte 0 und m Blättern; jeder neue Knoten verbindet sich mit m verschiedenen
    bisherigen Knoten, gezogen mit Wahrscheinlichkeit proportional zum Grad. Kantenzahl m (N - m), mittlerer Grad 2 m (N - m) / N; die neuen Knoten haben mindestens Grad m, die m Blätter des Startsterns können bei kleinem N darunter liegen."""
    if m < 1 or N < m + 1:
        raise ValueError(f"BA braucht m >= 1 und N >= m + 1 (N = {N}, m = {m})")
    rng = SplitMix64(seed)
    kanten = [(0, i) for i in range(1, m + 1)]
    gezogen = [0] * m + list(range(1, m + 1))      # jeder Knoten so oft, wie er Kanten hat
    for quelle in range(m + 1, N):
        ziele = set()
        while len(ziele) < m:
            ziele.add(gezogen[rng.below(len(gezogen))])
        for z in sorted(ziele):
            kanten.append((quelle, z))
        gezogen.extend(sorted(ziele))
        gezogen.extend([quelle] * m)
    return np.array(kanten, dtype=np.int64).reshape(-1, 2)


def erzeuge(typ: str, N: int, seed: int, k: int = 8):
    """Netz vom Typ `typ` ('reg', 'gnp', 'ba') mit Mittelgrad k (BA: m = k / 2)."""
    if typ == "reg":
        return regulaer(N, k, seed)
    if typ == "gnp":
        return gnp(N, float(k), seed)
    if typ == "ba":
        return barabasi_albert(N, max(1, k // 2), seed)
    raise ValueError(f"Netztyp {typ!r} unbekannt")


def grade(kanten, N: int):
    """Gradfolge (Länge N) aus der Kantenliste."""
    return np.bincount(np.asarray(kanten).ravel(), minlength=N).astype(np.int64)


def gradmomente(kanten, N: int):
    """(<k>, <k²>) des Netzes: Mittel von Grad und Grad im Quadrat über alle Knoten."""
    d = grade(kanten, N).astype(float)
    return float(d.mean()), float((d * d).mean())
