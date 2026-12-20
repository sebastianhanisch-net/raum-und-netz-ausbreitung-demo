"""Orakel-Tests: jede Kernroutine gegen einen ANDEREN Rechenweg (DEMO-PLAYBOOK §12).

* Cluster: scipy gegen Union-Find gegen Breitensuche gegen networkx (Bibliothek nur hier, `importorskip`).
* Torus-Kanten: gegen networkx `grid_2d_graph(periodic=True)` (4er), Kantenzahl und Grad (4er und 8er).
* Erzeuger: regulär genau Grad k, einfach, ohne Dreiecksüberschuss; G(n,p) gegen Binomial (Mittel und Streuung der Kantenzahl, ⟨k²⟩); BA m (N − m) Kanten, Mindestgrad m, gegen networkx.
* Gleichung gegen `scipy.optimize.brentq`; Perkolationsformel gegen die Simulation auf einem eigenen regulären Graphen (Band) und gegen die Iteration (tests/test_handbeispiele.py).
* Kreuzung gegen Handrechnung; Münzen gegen die skalare Folge."""

import math
from collections import deque

import numpy as np
import pytest

import rna_cluster as CL
import rna_formeln as F
import rna_gitter as G
import rna_netz as Nz
import rna_perkolation as P
import rna_strom as S
from rna_rng import SplitMix64


def bfs_groessen(a, b, n):
    adj = [[] for _ in range(n)]
    for x, y in zip(np.asarray(a).tolist(), np.asarray(b).tolist()):
        adj[x].append(y)
        adj[y].append(x)
    gesehen, out = [False] * n, []
    for s in range(n):
        if gesehen[s]:
            continue
        gesehen[s] = True
        dq, z = deque([s]), 0
        while dq:
            u = dq.popleft()
            z += 1
            for w in adj[u]:
                if not gesehen[w]:
                    gesehen[w] = True
                    dq.append(w)
        out.append(z)
    return sorted(out)


# ---------------------------------------------------------------- Cluster
def test_clustergroessen_handrechnung(pfad_graph):
    a, b, n = pfad_graph
    for verfahren in ("scipy", "unionfind", "auto"):
        assert sorted(CL.clustergroessen(a, b, n, verfahren).tolist()) == [1, 3, 5], verfahren


def test_clustergroessen_vier_wege_auf_40_zufallsgraphen():
    nx = pytest.importorskip("networkx")
    rng = SplitMix64(2024)
    for _ in range(40):
        n = 5 + rng.below(40)
        m = rng.below(2 * n)
        a = np.array([rng.below(n) for _ in range(m)], dtype=np.int64)
        b = np.array([rng.below(n) for _ in range(m)], dtype=np.int64)
        keep = a != b
        a, b = a[keep], b[keep]
        ref = bfs_groessen(a, b, n)
        gr = nx.Graph()
        gr.add_nodes_from(range(n))
        gr.add_edges_from(zip(a.tolist(), b.tolist()))
        assert sorted(len(c) for c in nx.connected_components(gr)) == ref
        assert sorted(CL.clustergroessen_scipy(a, b, n).tolist()) == ref
        assert sorted(CL.clustergroessen_unionfind(a, b, n).tolist()) == ref
        assert int(CL.clustergroessen(a, b, n).sum()) == n


# ---------------------------------------------------------------- Torus
@pytest.mark.parametrize("L", [3, 4, 5, 8, 17])
def test_torus_kantenzahl_grad_und_einfachheit(L):
    for art in (4, 8):
        a, b = G.torus_kanten(L, art)
        assert len(a) == G.kantenzahl(L, art) == (art // 2) * L * L
        assert np.all(a != b)
        paare = {(min(x, y), max(x, y)) for x, y in zip(a.tolist(), b.tolist())}
        assert len(paare) == len(a)
        grad = np.bincount(np.concatenate([a, b]), minlength=L * L)
        assert np.all(grad == art), (L, art)


@pytest.mark.parametrize("L", [3, 5, 8])
def test_torus_4er_gleich_networkx_periodisches_gitter(L):
    nx = pytest.importorskip("networkx")
    a, b = G.torus_kanten(L, 4)
    unsere = {(min(x, y), max(x, y)) for x, y in zip(a.tolist(), b.tolist())}
    ref = nx.grid_2d_graph(L, L, periodic=True)
    ref_paare = {tuple(sorted((x * L + y, u * L + v))) for (x, y), (u, v) in ref.edges()}
    assert unsere == ref_paare


def test_torus_randfaelle():
    with pytest.raises(ValueError):
        G.torus_kanten(2, 4)
    with pytest.raises(ValueError):
        G.torus_kanten(5, 6)


# ---------------------------------------------------------------- Erzeuger
def kanten_einfach(e, n):
    paare = {(min(x, y), max(x, y)) for x, y in e.tolist()}
    return len(paare) == len(e) and bool(np.all(e[:, 0] != e[:, 1])) and bool(e.min() >= 0) and bool(e.max() < n)


@pytest.mark.parametrize("N,k", [(50, 3), (200, 8), (101, 4), (60, 7), (10, 9), (30, 0)])
def test_regulaer_hat_genau_grad_k_und_ist_einfach(N, k):
    e = Nz.regulaer(N, k, seed=N * 31 + k)
    assert len(e) == N * k // 2
    if len(e):
        assert kanten_einfach(e, N)
    assert np.all(Nz.grade(e, N) == k)


def test_regulaer_ungerades_produkt_und_zu_grosses_k_werden_abgelehnt():
    with pytest.raises(ValueError):
        Nz.regulaer(101, 7, 1)          # N * k ungerade
    with pytest.raises(ValueError):
        Nz.regulaer(10, 10, 1)          # k nicht kleiner als N


def test_regulaer_ist_gemischt_dreiecke_wie_im_zufallsnetz():
    """Im zufällig regulären Netz mit Grad 8 sind es im Mittel (k − 1)³ / 6 ≈ 57 Dreiecke (unabhängig von N); der Ausgangsring hätte 3 N = 1500."""
    N = 500
    e = Nz.regulaer(N, 8, 3)
    A = np.zeros((N, N))
    A[e[:, 0], e[:, 1]] = 1
    A = A + A.T
    dreiecke = np.trace(A @ A @ A) / 6
    assert 20 <= dreiecke <= 130, dreiecke


def test_gnp_kantenzahl_gleich_binomial():
    """Gilbert-G(n,p): Kantenzahl ~ Binomial(N(N−1)/2, c/(N−1)): Mittel c N / 2 innerhalb 4 Standardfehlern, Streuung im Verhältnis 0,4 bis 1,8 zur Binomialvarianz."""
    N, c, reps = 100, 8.0, 80
    zahlen = np.array([len(Nz.gnp(N, c, seed=1000 + i)) for i in range(reps)], dtype=float)
    npair, p = N * (N - 1) // 2, c / (N - 1)
    var = npair * p * (1 - p)
    assert abs(zahlen.mean() - npair * p) < 4 * math.sqrt(var / reps)
    assert 0.4 < zahlen.var(ddof=1) / var < 1.8
    e = Nz.gnp(N, c, seed=5)
    assert kanten_einfach(e, N)


def test_gnp_zweites_moment_gleich_formel_fuer_binomialgrade():
    """⟨k²⟩ = Var + Mittel² = (N − 1) p (1 − p) + c² für Binomialgrade; Mittel über 20 Graphen mit N = 400 innerhalb 4 Standardfehlern."""
    N, c = 400, 8.0
    p = c / (N - 1)
    w = np.array([Nz.gradmomente(Nz.gnp(N, c, seed=300 + i), N)[1] for i in range(20)])
    assert abs(w.mean() - (c * (1 - p) + c * c)) < 4 * w.std(ddof=1) / math.sqrt(20)


def test_gnp_ohne_kanten_und_randfaelle():
    assert len(Nz.gnp(1, 8.0, 1)) == 0 and len(Nz.gnp(2, 0.0, 1)) == 0
    assert len(Nz.gnp(2, 1.0, 1)) == 1                                  # p = 1: die einzige Kante


@pytest.mark.parametrize("N,m", [(10, 4), (50, 4), (200, 2), (5, 4)])
def test_ba_kantenzahl_mindestgrad_der_neuen_knoten_und_keine_mehrfachkanten(N, m):
    e = Nz.barabasi_albert(N, m, seed=N + m)
    assert len(e) == m * (N - m)
    assert kanten_einfach(e, N)
    assert N == m + 1 or Nz.grade(e, N)[m + 1:].min() >= m             # ab Knoten m + 1 mindestens Grad m; die m Blätter des Startsterns können darunter liegen (wie bei networkx)


def test_ba_gegen_networkx_mittelgrad_und_zweites_moment():
    nx = pytest.importorskip("networkx")
    N, m = 2000, 4
    unsere = [Nz.gradmomente(Nz.barabasi_albert(N, m, 40 + i), N) for i in range(10)]
    ref = []
    for i in range(10):
        d = np.array([x for _, x in nx.barabasi_albert_graph(N, m, seed=40 + i).degree()], dtype=float)
        ref.append((d.mean(), (d * d).mean()))
    assert [u[0] for u in unsere] == pytest.approx([r[0] for r in ref], abs=1e-9)     # 2 m (N − m) / N, exakt
    k2_u, k2_r = np.mean([u[1] for u in unsere]), np.mean([r[1] for r in ref])
    assert abs(k2_u - k2_r) / k2_r < 0.2


def test_erzeuge_und_fehler():
    for typ in Nz.NETZ_TYPEN:
        e = Nz.erzeuge(typ, 60, 7)
        assert kanten_einfach(e, 60)
    with pytest.raises(ValueError):
        Nz.erzeuge("xyz", 10, 1)
    with pytest.raises(ValueError):
        Nz.barabasi_albert(3, 4, 1)


# ---------------------------------------------------------------- Formeln
def test_gleichung_gegen_brentq():
    sp = pytest.importorskip("scipy.optimize")
    for R0 in (1.01, 1.1, 1.5, 2.0, 3.0, 5.0, 8.0):
        ref = sp.brentq(lambda r: 1 - math.exp(-R0 * r) - r, 1e-9 + (R0 - 1) / R0 ** 2 * 0.1, 1.0 - 1e-15) if R0 > 1.0 else 0.0
        assert F.gleichung(R0) == pytest.approx(ref, abs=1e-9), R0


def test_gleichung_niveau_geschlossen():
    """T beim Niveau r: R0 = −ln(1 − r)/r; Probe mit der Gleichung selbst."""
    for k1 in (4.0, 8.0, 7.9968):
        for r in (0.05, 0.25, 0.5):
            T = F.gleichung_T_bei_niveau(k1, r)
            assert F.gleichung(k1 * T) == pytest.approx(r, abs=1e-9)
    assert F.gleichung_T_bei_niveau(8.0, 0.05) == pytest.approx(0.1282, abs=1e-4)


def test_perkolationsformel_gegen_simulation_auf_eigenem_regulaeren_graphen():
    """Regulär Grad 8, N = 2000, 30 Realisierungen (SplitMix64): P(≥ 5 %) und bedingte Endgröße gegen S (Band 0,02); unbedingte Endgröße gegen S² (Band 0,02)."""
    N = 2000
    e = Nz.regulaer(N, 8, 7)
    a, b = e[:, 0], e[:, 1]
    pk = F.gradverteilung_regulaer(8)
    for T in (0.2, 0.4):
        S_ = F.formel_S(pk, T)
        r = P.messreihe(a, b, N, [T], 30, 0xC0FFEE + int(T * 100), pcts=(5,))
        assert r.p[0, 0] == pytest.approx(S_, abs=0.02)
        assert r.bedingt(5)[0] == pytest.approx(S_, abs=0.02)
        assert r.mittel[0] == pytest.approx(S_ ** 2, abs=0.02)


def test_formel_kreuzung_ohne_raster_gegen_verschachtelte_bisektion():
    for pk in (F.gradverteilung_regulaer(8), F.gradverteilung_poisson(8.0), F.gradverteilung_zwei_grade(8)):
        for niveau in (0.05, 0.25):
            T = F.formel_T_bei_niveau(pk, niveau)
            assert F.formel_S(pk, T) == pytest.approx(niveau, abs=1e-8)


# ---------------------------------------------------------------- Kreuzung und Münzen
def test_kreuzung_handrechnung_und_status():
    k = P.kreuzung([0, 1, 2, 3], [0.0, 0.2, 0.8, 1.0], 0.5)
    assert k.t == pytest.approx(1.5) and k.status == "ok"
    k = P.kreuzung([0, 1, 2], [0.0, 0.2, 0.4], 0.5)
    assert math.isnan(k.t) and k.status == "nie"
    k = P.kreuzung([0, 1, 2], [0.6, 0.8, 1.0], 0.5)
    assert math.isnan(k.t) and k.status == "schon_darueber"
    k = P.kreuzung([0, 1], [0.5, 1.0], 0.5)                                # genau auf dem Niveau im ersten Punkt: schon darüber
    assert k.status == "schon_darueber"
    k = P.kreuzung([0, 1], [0.0, 0.5], 0.5)                                # genau auf dem Niveau im letzten Punkt: Kreuzung dort
    assert k.t == pytest.approx(1.0) and k.status == "ok"


def test_muenzen_gleich_der_skalaren_folge_und_zaehlerbereiche_ueberlappen_nicht():
    g = SplitMix64(9)
    skalar = np.array([g.random() for _ in range(30)])
    assert np.array_equal(P.muenzen(9, 0, 30), skalar)
    assert np.array_equal(P.muenzen(9, 1, 30), np.array([S.uniform(9, 30 + k) for k in range(1, 31)]))    # Realisierung 1 beginnt beim Zähler 31
    assert not set(P.muenzen(9, 0, 50).tolist()) & set(P.muenzen(9, 1, 50).tolist())


def test_schwelle_in_knoten_ganzzahlig():
    assert P.knoten_schwelle(5, 1000) == 50 and P.knoten_schwelle(1, 1000) == 10 and P.knoten_schwelle(5, 1001) == 51
    assert P.knoten_schwelle(1, 9) == 1 and P.knoten_schwelle(50, 9) == 5 and P.knoten_schwelle(100, 9) == 9
