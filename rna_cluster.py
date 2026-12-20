"""Clustergrößen: Größen der Zusammenhangskomponenten eines ungerichteten Graphen aus einer Kantenliste.

Hauptweg scipy (`connected_components`); fehlt scipy, rechnet derselbe Aufruf mit einer Union-Find-Struktur in reinem Python (Rückfall, auch Orakel
in den Tests). Die Reihenfolge der Größen ist nicht festgelegt; nur ihre Summe (= Zahl der Knoten) und die Multimenge sind es."""

import numpy as np

try:  # scipy steht in requirements.txt; der Rückfall hält die Demo auch ohne lauffähig
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    HAT_SCIPY = True
except ImportError:  # pragma: no cover - nur ohne scipy
    HAT_SCIPY = False


def clustergroessen_scipy(a, b, n_knoten: int):
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n_knoten, n_knoten))
    _, label = connected_components(g, directed=False)
    return np.bincount(label)


def clustergroessen_unionfind(a, b, n_knoten: int):
    """Union-Find mit Pfadhalbierung und Vereinigung nach Größe (reines Python)."""
    eltern = list(range(n_knoten))
    groesse = [1] * n_knoten

    def wurzel(x):
        while eltern[x] != x:
            eltern[x] = eltern[eltern[x]]
            x = eltern[x]
        return x

    for u, v in zip(np.asarray(a).tolist(), np.asarray(b).tolist()):
        ru, rv = wurzel(u), wurzel(v)
        if ru == rv:
            continue
        if groesse[ru] < groesse[rv]:
            ru, rv = rv, ru
        eltern[rv] = ru
        groesse[ru] += groesse[rv]
    return np.array([groesse[x] for x in range(n_knoten) if eltern[x] == x], dtype=np.int64)


def clustergroessen(a, b, n_knoten: int, verfahren: str = "auto"):
    """Größen aller Cluster (auch der Einzelknoten) als Feld ganzer Zahlen; Summe = n_knoten."""
    if n_knoten < 1:
        raise ValueError("mindestens ein Knoten")
    if verfahren == "unionfind" or (verfahren == "auto" and not HAT_SCIPY):
        return clustergroessen_unionfind(a, b, n_knoten)
    return clustergroessen_scipy(a, b, n_knoten)
