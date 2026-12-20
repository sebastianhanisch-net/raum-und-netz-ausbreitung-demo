"""Handwerte als Rechnung, mit anderem Rechenweg als der Kern (Aufzählung aller Kantenbelegungen, exakte Brüche, geschlossene Formeln, Quadratur).

A  3 x 3-Torus (4er, 18 Kanten): ALLE 2^18 Belegungen aufgezählt; P(s = 1) = (1 - T)^4 = 1/16, P(s = 2) = 4 / 2^7 = 1/32 bei T = 1/2; erwartete Endgröße 483193/589824.
B  zweiter Weg: die SIR-Kette Generation für Generation gibt dieselben Brüche (Beleg: SIR mit einmaliger Weitergabe = Bond-Perkolation).
C  Kern (Union-Find) über alle 2^18 Belegungen gegen die Aufzählung; scipy-Weg gegen Union-Find an einer Stichprobe.
D  Schwellenformeln als Brüche; Äquivalenz „Schwelle = 1/⟨k⟩ genau bei ⟨k²⟩ = ⟨k⟩² + ⟨k⟩“.
E  Gleichung gegen Handwerte; Perkolationsformel (Iteration von 0) gegen den Kern; Poisson = Gleichung; Zwei-Grade-Netz.
F  Münzmodell gegen Markov-SIR auf dem Baum mit Grad 4 (geschlossen, Quadratur, Verzweigungsprozess); T = β/(β+γ); R0 = ⟨k⟩T gegen β⟨k⟩.
G  Rasterartefakt: lineare Interpolation auf dem Raster 0,01 liegt bei konvexer Kurve unter der exakten Wurzel."""

import math
from collections import deque
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pytest

import rna_cluster as CL
import rna_formeln as F
import rna_gitter as G
import rna_perkolation as P
import rna_strom as S
from rna_rng import SplitMix64

KANTEN3 = None


def _kanten3():
    a, b = G.torus_kanten(3, 4)
    return list(zip(a.tolist(), b.tolist()))


def popcount(x):
    return bin(x).count("1")


# ---------------------------------------------------------------- Aufzählung (Weg 1): alle 2^18 Belegungen, bit-parallele Erreichbarkeit von Knoten 0
@pytest.fixture(scope="module")
def aufzaehlung():
    kanten = _kanten3()
    M = len(kanten)
    cfg = np.arange(1 << M, dtype=np.int64)
    reach = np.full(cfg.shape, 1, dtype=np.int64)
    pres = [(cfg >> e) & 1 for e in range(M)]
    for _ in range(8):
        alt = reach.copy()
        for e, (a, b) in enumerate(kanten):
            reach |= (((reach >> a) & 1) & pres[e]) << b
            reach |= (((reach >> b) & 1) & pres[e]) << a
        if np.array_equal(alt, reach):
            break
    groesse = np.zeros(cfg.shape, dtype=np.int64)
    for k in range(9):
        groesse += (reach >> k) & 1
    offen = np.zeros(cfg.shape, dtype=np.int64)
    for k in range(M):
        offen += (cfg >> k) & 1
    nes = np.zeros((M + 1, 10), dtype=np.int64)
    np.add.at(nes, (offen, groesse), 1)
    return cfg, groesse, offen, nes


def verteilung(nes, T):
    M = nes.shape[0] - 1
    return {s: sum(int(nes[e, s]) * T ** e * (1 - T) ** (M - e) for e in range(M + 1)) for s in range(1, 10)}


def test_handwerte_endgroessenverteilung_bei_t_halb(aufzaehlung):
    _cfg, _g, _o, nes = aufzaehlung
    assert int(nes.sum()) == 1 << 18 and int(nes[:, 0].sum()) == 0
    vp = verteilung(nes, Fraction(1, 2))
    assert sum(vp.values()) == 1
    assert vp[1] == Fraction(1, 16)       # (1 - T)^4: alle vier Kanten des Knotens 0 zu
    assert vp[2] == Fraction(1, 32)       # 4 Nachbarn · T · (1 - T)^(4 + 3 + 3) ... = 4 / 2^7
    es = sum(s * p for s, p in vp.items()) / 9
    assert es == Fraction(483193, 589824) and abs(float(es) - 0.8192) < 5e-5


def test_schwellen_der_definitionen_auf_dem_3x3_torus(aufzaehlung):
    """T mit P(Endgröße >= a) = 1/2 wächst mit a (2 < 3 < 5 < 9); a = 2 hat die geschlossene Form 1 - 2^(-1/4)."""
    _cfg, _g, _o, nes = aufzaehlung

    def p_min(a, T):
        return sum(int(nes[e, s]) * T ** e * (1 - T) ** (18 - e) for e in range(19) for s in range(a, 10))

    def schwelle(a):
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if p_min(a, mid) < 0.5 else (lo, mid)
        return (lo + hi) / 2

    ta = {a: schwelle(a) for a in (2, 3, 5, 9)}
    assert ta[2] == pytest.approx(1 - 0.5 ** 0.25, abs=1e-9)
    assert ta[2] < ta[3] < ta[5] < ta[9] and ta[9] - ta[2] > 0.15


# ---------------------------------------------------------------- SIR-Kette (Weg 2)
def sir_kette_verteilung(T):
    kanten = _kanten3()
    nbr = [0] * 9
    for a, b in kanten:
        nbr[a] |= 1 << b
        nbr[b] |= 1 << a
    voll = (1 << 9) - 1

    @lru_cache(maxsize=None)
    def ende(I, R):
        sus = [j for j in range(9) if (voll & ~(I | R)) >> j & 1]
        p = [1 - (1 - T) ** popcount(nbr[j] & I) for j in sus]
        R2 = R | I
        res = {}
        for wahl in range(1 << len(sus)):
            pr, J = Fraction(1), 0
            for i, j in enumerate(sus):
                if (wahl >> i) & 1:
                    pr *= p[i]
                    J |= 1 << j
                else:
                    pr *= 1 - p[i]
                if pr == 0:
                    break
            if pr == 0:
                continue
            if J == 0:
                res[popcount(R2)] = res.get(popcount(R2), 0) + pr
            else:
                for s, q in ende(J, R2).items():
                    res[s] = res.get(s, 0) + pr * q
        return res

    return ende(1, 0)


@pytest.mark.parametrize("T", [Fraction(1, 2), Fraction(1, 3)])
def test_sir_kette_gibt_dieselben_brueche_wie_die_perkolation(aufzaehlung, T):
    _cfg, _g, _o, nes = aufzaehlung
    vp = verteilung(nes, T)
    vk = sir_kette_verteilung(T)
    for s in range(1, 10):
        assert vp[s] == vk.get(s, 0), s


# ---------------------------------------------------------------- Kern gegen Aufzählung
def test_kern_ueber_alle_belegungen_gleich_der_aufzaehlung(aufzaehlung):
    """Union-Find des Kerns auf jeder der 2^18 Belegungen: Summe s² / 81 gewichtet mit T^e (1 - T)^(18 - e) = erwartete Endgröße der Aufzählung (der Torus ist knotentransitiv)."""
    _cfg, _g, offen, nes = aufzaehlung
    a, b = G.torus_kanten(3, 4)
    kanten = np.stack([a, b], axis=1)
    summe_s2 = np.zeros(1 << 18)
    for c in range(1 << 18):
        m = ((c >> np.arange(18)) & 1).astype(bool)
        s = CL.clustergroessen_unionfind(kanten[m, 0], kanten[m, 1], 9)
        summe_s2[c] = float((s * s).sum())
    e = np.array([popcount(c) for c in range(1 << 18)])
    assert np.array_equal(e, offen)
    for T in (0.5, 1 / 3, 0.2):
        gew = T ** e * (1 - T) ** (18 - e)
        kern = float((gew * summe_s2).sum() / 81)
        exakt = sum(s * p for s, p in verteilung(nes, T).items()) / 9
        assert kern == pytest.approx(float(exakt), abs=1e-12), T


def test_scipy_gleich_unionfind_an_zufallsbelegungen():
    a, b = G.torus_kanten(3, 4)
    rng = SplitMix64(5)
    for _ in range(300):
        m = np.array([rng.below(2) for _ in range(18)], dtype=bool)
        s1 = np.sort(CL.clustergroessen_scipy(a[m], b[m], 9))
        s2 = np.sort(CL.clustergroessen_unionfind(a[m], b[m], 9))
        assert np.array_equal(s1, s2)


def test_muenzmodell_der_app_gegen_die_exakte_erwartung():
    """Kern mit Münzen u < T (SplitMix64, zählerbasiert) auf dem 3 x 3-Torus, 4000 Realisierungen bei T = 1/2: Mittel von Σ s²/N² gegen 483193/589824 innerhalb von 4 Standardfehlern."""
    a, b = G.torus_kanten(3, 4)
    werte = []
    for r in range(4000):
        u = P.muenzen(77, r, 18)
        s = P.realisierung_groessen(a, b, 9, u, 0.5)
        werte.append(float((s * s).sum()) / 81)
    werte = np.array(werte)
    assert abs(werte.mean() - 483193 / 589824) < 4 * werte.std(ddof=1) / math.sqrt(len(werte))


def test_torus_8er_mit_l3_ist_der_vollstaendige_graph_und_gleich_reed_frost():
    """8er-Torus 3 x 3 = K9 (36 Kanten); erwartete Endgröße gegen die exakte Reed-Frost-Kette bei T = 1/2 innerhalb von 4 Standardfehlern."""
    a, b = G.torus_kanten(3, 8)
    assert len(a) == 36 and len({(min(x, y), max(x, y)) for x, y in zip(a.tolist(), b.tolist())}) == 36

    def reed_frost(n, T):
        zust, erg = {(n - 1, 1): Fraction(1)}, Fraction(0)
        while zust:
            neu = {}
            for (Sx, I), p in zust.items():
                q = (1 - T) ** I
                for S2 in range(Sx + 1):
                    pr = math.comb(Sx, S2) * q ** S2 * (1 - q) ** (Sx - S2)
                    if pr == 0:
                        continue
                    if Sx - S2 == 0:
                        erg += p * pr * (n - S2)
                    else:
                        neu[(S2, Sx - S2)] = neu.get((S2, Sx - S2), 0) + p * pr
            zust = neu
        return erg

    assert reed_frost(9, Fraction(1)) == 9 and reed_frost(9, Fraction(0)) == 1
    exakt = float(reed_frost(9, Fraction(1, 2))) / 9
    werte = []
    for r in range(4000):
        s = P.realisierung_groessen(a, b, 9, P.muenzen(78, r, 36), 0.5)
        werte.append(float((s * s).sum()) / 81)
    werte = np.array(werte)
    assert abs(werte.mean() - exakt) < 4 * werte.std(ddof=1) / math.sqrt(len(werte))


# ---------------------------------------------------------------- D: Schwellenformeln als Brüche
@pytest.mark.parametrize("k", [3, 4, 8])
def test_regulaere_schwellen_als_brueche(k):
    k1, k2 = Fraction(k), Fraction(k * k)
    assert k1 / (k2 - k1) == Fraction(1, k - 1)           # Baum
    assert F.schwelle_baum(k, k * k) == pytest.approx(1 / (k - 1), abs=1e-15)
    assert F.schwelle_mittelfeld(k) == pytest.approx(1 / k, abs=1e-15)
    assert F.schwelle_sis(k, k * k) == pytest.approx(1 / k, abs=1e-15)    # nur bei regulären Netzen gleich 1/⟨k⟩
    assert Fraction(1, k) < Fraction(1, k - 1)


def test_poisson_schwellen_und_die_zwei_formeln():
    pk = F.gradverteilung_poisson(8.0)
    k1, k2 = F.momente(pk)
    assert k1 == pytest.approx(8.0, abs=1e-10) and k2 == pytest.approx(72.0, abs=1e-9)    # c² + c
    assert F.schwelle_baum(k1, k2) == pytest.approx(1 / 8, abs=1e-10)                  # gleich dem homogenen Mittelfeld
    assert F.schwelle_sis(k1, k2) == pytest.approx(1 / 9, abs=1e-10)                   # Falle: SIS-Schwelle 1/(c + 1), nicht 1/c


@pytest.mark.parametrize("k1,k2,gilt", [(8, 72, True), (8, 64, False), (8, 186, False), (3, 12, True), (5, 30, True), (5, 31, False), (2, 6, True), (4, 20, True), (4, 16, False)])
def test_schwelle_gleich_mittelfeld_genau_bei_k2_gleich_k1_quadrat_plus_k1(k1, k2, gilt):
    assert (Fraction(k1) / (Fraction(k2) - k1) == Fraction(1, k1)) == gilt
    assert (k2 == k1 * k1 + k1) == gilt
    assert F.schwelle_gleich_mittelfeld(k1, k2) == gilt


@pytest.mark.parametrize("k1,k2", [(Fraction(3), Fraction(9)), (Fraction(2), Fraction(5)), (Fraction(8), Fraction(72)), (Fraction(5, 2), Fraction(53, 10))])
def test_molloy_reed_bruecke(k1, k2):
    """T_c = 1/(κ − 1) mit κ = ⟨k²⟩/⟨k⟩; T_c < 1 genau bei κ > 2."""
    kappa = k2 / k1
    assert k1 / (k2 - k1) == 1 / (kappa - 1)
    assert (kappa > 2) == (k1 / (k2 - k1) < 1)


# ---------------------------------------------------------------- E: Gleichung und Perkolationsformel
@pytest.mark.parametrize("R0,erwartet", [(1.1, 0.17613), (1.5, 0.58281), (2.0, 0.79681), (3.0, 0.94048)])
def test_gleichung_gegen_handwerte_und_iteration(R0, erwartet):
    r = F.gleichung(R0)
    assert r == pytest.approx(erwartet, abs=6e-6)
    assert 1 - math.exp(-R0 * r) == pytest.approx(r, abs=1e-12)
    x = 1.0                                   # zweiter Weg: Iteration von 1 aus
    for _ in range(300000):
        xn = 1 - math.exp(-R0 * x)
        if abs(xn - x) < 1e-15:
            break
        x = xn
    assert r == pytest.approx(x, abs=1e-9)


@pytest.mark.parametrize("T,erwartet", [(0.3, 0.3137), (0.5, 0.7968), (0.6, 0.8786), (0.7, 0.9250)])
def test_gleichung_bei_r0_gleich_4t(T, erwartet):
    assert round(F.gleichung(4 * T), 4) == erwartet
    assert F.gleichung(1.0) == 0.0 and F.gleichung(0.5) == 0.0     # nicht über 1: keine Ausbreitung


def pgf_iteration(pk, T):
    """Zweiter Weg zur Perkolationsformel: Iteration v -> 1 - T + T G1(v) von 0 aus (kleinste Lösung), dann S = 1 - G0(v)."""
    mk = sum(k * p for k, p in enumerate(pk))
    v = 0.0
    for _ in range(300000):
        vn = 1 - T + T * sum(k * p * v ** (k - 1) for k, p in enumerate(pk) if k > 0) / mk
        if abs(vn - v) < 1e-15:
            v = vn
            break
        v = vn
    return 1 - sum(p * v ** k for k, p in enumerate(pk))


def test_poisson_formel_gleich_gleichung_und_gegen_iteration():
    """G(n,p): die Perkolationsformel IST die Endgrößengleichung mit R0 = cT (Formel gegen Formel, keine Messung)."""
    pk = F.gradverteilung_poisson(8.0)
    for T in (0.13, 0.135, 0.15, 0.2, 0.3, 0.5):
        assert F.formel_S(pk, T) == pytest.approx(F.gleichung(8 * T), abs=1e-9)
        assert pgf_iteration(pk, T) == pytest.approx(F.formel_S(pk, T), abs=1e-9)


def test_regulaer_grad_8_formel_gegen_gleichung():
    pk = F.gradverteilung_regulaer(8)
    assert round(F.formel_S(pk, 0.2), 4) == 0.6233 and round(F.formel_S(pk, 0.4), 4) == 0.9801
    assert F.formel_S(pk, 0.15) == pytest.approx(0.123, abs=1e-3) and F.gleichung(8 * 0.15) == pytest.approx(0.314, abs=1e-3)
    for T in (0.2, 0.4):
        assert pgf_iteration(pk, T) == pytest.approx(F.formel_S(pk, T), abs=1e-9)


def test_baumformel_grad_4():
    pk = F.gradverteilung_regulaer(4)
    assert F.formel_S(pk, 0.30) == 0.0                                 # unter 1/3 keine Ausbreitung
    S4 = F.formel_S(pk, 0.40)
    assert 0.4 < S4 < 0.9
    lo, hi = 0.0, 1 - 1e-6                                              # zweiter Weg: Bisektion von v = 1 - T + T v³ von Hand
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid - (1 - 0.4 + 0.4 * mid ** 3) < 0 else (lo, mid)
    assert 1 - ((lo + hi) / 2) ** 4 == pytest.approx(S4, abs=1e-9)


def test_zwei_grade_netz_gleiche_schwelle_andere_kurve():
    pk = F.gradverteilung_zwei_grade(8)                                 # Grade 6 und 12 mit 2/3 und 1/3
    assert F.momente(pk) == (pytest.approx(8.0), pytest.approx(72.0))
    assert F.schwelle_baum(*F.momente(pk)) == pytest.approx(1 / 8, abs=1e-12)
    d = []
    for T in (0.13, 0.15, 0.2, 0.3, 0.5):
        lo, hi = 0.0, 1 - 1e-9                                           # zweiter Weg: Bisektion von v = 1 - T + T (v^5 + v^11)/2
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if 1 - T + T * (mid ** 5 + mid ** 11) / 2 - mid > 0 else (lo, mid)
        v = (lo + hi) / 2
        s_bisekt = 1 - (2 / 3) * v ** 6 - (1 / 3) * v ** 12
        assert F.formel_S(pk, T) == pytest.approx(s_bisekt, abs=1e-7)
        d.append(abs(F.formel_S(pk, T) - F.gleichung(8 * T)))
    assert max(d) > 1e-3 and max(d) < 0.01                               # bis etwa 0,008 daneben
    assert F.formel_S(pk, 0.12) < 1e-6 and F.formel_S(pk, 0.13) > 0.01


# ---------------------------------------------------------------- F: Münzmodell gegen Markov-SIR
def test_ausbruchswahrscheinlichkeit_muenz_gegen_markov_auf_dem_baum_grad_4():
    v = (math.sqrt(5) - 1) / 2
    assert v == pytest.approx(0.5 + 0.5 * v ** 3, abs=1e-15)
    p_muenz = 1 - v ** 4
    assert p_muenz == pytest.approx((3 * math.sqrt(5) - 5) / 2, abs=1e-14)
    assert F.formel_S(F.gradverteilung_regulaer(4), 0.5) == pytest.approx(p_muenz, abs=1e-9)
    q = 0.0                                    # Markov: q = (1 + q + q² + q³)/4, Lösung √2 − 1
    for _ in range(200000):
        qn = (1 + q + q * q + q ** 3) / 4
        if abs(qn - q) < 1e-16:
            break
        q = qn
    assert q == pytest.approx(math.sqrt(2) - 1, abs=1e-9)
    xs = np.linspace(0, 1, 2001)
    f = (xs + (1 - xs) * q) ** 4
    simpson = (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum()) / (3 * 2000)
    p_markov = 1 - simpson
    assert p_markov == pytest.approx(1 - (1 + q + q ** 2 + q ** 3 + q ** 4) / 5, abs=1e-9)
    assert round(p_muenz, 3) == 0.854 and round(p_markov, 3) == 0.663


def test_verzweigungsprozess_bestaetigt_beide_ausbruchswahrscheinlichkeiten():
    def lauf(modell, runs, seed, schwelle=60):
        rng = SplitMix64(seed)
        aus = 0
        for _ in range(runs):
            gen, erste = 1, True
            while 0 < gen < schwelle:
                neu = 0
                for _i in range(gen):
                    nn = 4 if erste else 3
                    erste = False
                    p = 0.5 if modell == "muenz" else 1 - math.exp(-(-math.log(1 - rng.random())))
                    neu += sum(1 for _j in range(nn) if rng.random() < p)
                gen = neu
            aus += gen >= schwelle
        return aus / runs

    runs = 6000
    se = math.sqrt(0.25 / runs)
    assert abs(lauf("muenz", runs, 21) - 0.8541) < 4 * se
    assert abs(lauf("markov", runs, 22) - 0.6627) < 4 * se


@pytest.mark.parametrize("k", [3, 4, 5, 6, 8])
def test_beta_gamma_umrechnung(k):
    b = Fraction(1, k - 2)
    assert b / (b + 1) == Fraction(1, k - 1)
    assert F.T_aus_beta_gamma(1 / (k - 2), 1.0) == pytest.approx(1 / (k - 1), abs=1e-15)


def test_r0_mit_t_gegen_verwechslung():
    """G(n,p), c = 8, β = 0,2, γ = 1: T = 1/6; Formel = Gleichung mit R0 = 4/3 gibt 0,454, die Verwechslung R0 = β⟨k⟩ = 1,6 gibt 0,642."""
    T = F.T_aus_beta_gamma(0.2, 1.0)
    assert T == pytest.approx(1 / 6, abs=1e-15)
    pk = F.gradverteilung_poisson(8.0)
    assert round(F.formel_S(pk, T), 3) == 0.454 == round(F.gleichung(8 * T), 3)
    assert round(F.gleichung(F.verwechslung_R0(8, 0.2)), 3) == 0.642
    assert F.gleichung(F.verwechslung_R0(8, 0.2)) - F.formel_S(pk, T) > 0.15


# ---------------------------------------------------------------- G: Rasterartefakt
def test_rasterartefakt_lineare_interpolation_liegt_bei_konvexer_kurve_zu_niedrig():
    pk = F.gradverteilung_regulaer(8)

    def S8(T):
        return F.formel_S(pk, T)

    lo, hi = 0.10, 0.20                                                  # exakte Wurzel von S(T) = 0,05 durch Bisektion von Hand
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if S8(mid) < 0.05 else (lo, mid)
    t_exakt = (lo + hi) / 2
    assert t_exakt == pytest.approx(F.formel_T_bei_niveau(pk, 0.05), abs=1e-9)     # Wurzel ohne Raster (parametrisch) gegen verschachtelte Bisektion

    def interp(h):
        Ts = [round(0.10 + h * i, 6) for i in range(int(0.10 / h) + 1)]
        return P.kreuzung(Ts, [S8(t) for t in Ts], 0.05).t

    t01, t0025 = interp(0.01), interp(0.0025)
    assert t01 < t_exakt and abs(t0025 - t_exakt) < abs(t01 - t_exakt) / 4
    assert t_exakt == pytest.approx(0.14562, abs=1e-5) and t01 == pytest.approx(0.14406, abs=1e-5) and t0025 == pytest.approx(0.14563, abs=2e-5)


def test_dualitaet_selbstduale_gitter_haelfte_aller_belegungen():
    """R Zeilen × (R − 1) Spalten: genau die Hälfte aller Kantenbelegungen verbindet oben und unten; 3 × 3 Knoten: 2752 von 4096 = 43/64 (nicht 1/2)."""
    def kreuzungen(R, Cn):
        kanten = []
        for r in range(R):
            for c in range(Cn):
                if c + 1 < Cn:
                    kanten.append((r * Cn + c, r * Cn + c + 1))
                if r + 1 < R:
                    kanten.append((r * Cn + c, (r + 1) * Cn + c))
        n, M = R * Cn, len(kanten)
        zaehl = 0
        for cfg in range(1 << M):
            adj = [[] for _ in range(n)]
            for e, (x, y) in enumerate(kanten):
                if (cfg >> e) & 1:
                    adj[x].append(y)
                    adj[y].append(x)
            seen = set(range(Cn))
            dq = deque(seen)
            while dq:
                u = dq.popleft()
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w)
                        dq.append(w)
            zaehl += any((R - 1) * Cn + c in seen for c in range(Cn))
        return zaehl, 1 << M

    for R in (2, 3):
        k, tot = kreuzungen(R, R - 1)
        assert 2 * k == tot
    k, tot = kreuzungen(3, 3)
    assert (k, tot) == (2752, 4096) and Fraction(k, tot) == Fraction(43, 64)
