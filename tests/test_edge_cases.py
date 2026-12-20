"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): L = 3, T = 0 und 1, N klein, Netz ohne Kanten, θ = 100 %, θ·N < 10, k ungerade bei N ungerade,
eine Realisierung, nan statt „Fehler 0“."""

import math

import numpy as np
import pytest

import rna_constants as C
import rna_evaluation as ev
import rna_gitter as G
import rna_netz as Nz
import rna_netzmessung as NM
import rna_perkolation as P


def test_t_null_und_t_eins_auf_dem_kleinsten_torus():
    """T = 0: jeder Knoten allein (Endgröße 1, unbedingt 1/N); T = 1: ein Cluster mit allen Knoten (P_θ = 1, unbedingt 1)."""
    a, b = G.torus_kanten(3, 4)
    r = P.messreihe(a, b, 9, [0.0, 1.0], 5, 1, pcts=(50, 100))
    assert r.mittel.tolist() == pytest.approx([1 / 9, 1.0])
    assert r.p[0].tolist() == [0.0, 0.0] and r.p[1].tolist() == [1.0, 1.0]
    assert r.zaehler[1].tolist() == [1.0, 1.0] and r.zaehler[0].tolist() == [0.0, 0.0]


def test_theta_hundert_prozent_verlangt_alle_knoten():
    assert P.knoten_schwelle(100, 9) == 9 and P.knoten_schwelle(100, 1000) == 1000


def test_unter_zehn_knoten_ist_theta_gesperrt_und_trivial():
    """θ N < 10: ein Einzelknoten zählt schon als „Ausbruch“ (bei T = 0 ist P_θ dann 1) – darum ist θ dort gesperrt."""
    assert not ev.theta_erlaubt(1, 16) and not ev.theta_erlaubt(1, 24) and ev.theta_erlaubt(1, 32) and ev.theta_erlaubt(5, 16)
    a, b = G.torus_kanten(3, 4)
    r = P.messreihe(a, b, 9, [0.0], 2, 1, pcts=(5,))
    assert P.knoten_schwelle(5, 9) == 1 and r.p[0, 0] == 1.0       # N = 9: 5 % sind ein Knoten, bei T = 0 ist jeder Einzelknoten schon ein „Ausbruch“
    a, b = G.torus_kanten(16, 4)
    r = P.messreihe(a, b, 256, [0.0], 2, 1, pcts=(1,))
    assert P.knoten_schwelle(1, 256) == 3 and r.p[0, 0] == 0.0     # N = 256: 1 % sind drei Knoten, Einzelknoten zählen nicht


def test_netz_ohne_kanten():
    leer = np.zeros(0, dtype=np.int64)
    r = P.messreihe(leer, leer, 10, [0.3, 0.9], 3, 1, pcts=(50,))
    assert r.mittel.tolist() == pytest.approx([0.1, 0.1]) and r.p[:, 0].tolist() == [0.0, 0.0]
    assert math.isnan(r.bedingt(50)[0])                     # kein Ausbruch: keine bedingte Endgröße, nicht 0
    assert len(Nz.regulaer(10, 0, 1)) == 0 and Nz.gradmomente(Nz.regulaer(10, 0, 1), 10) == (0.0, 0.0)


def test_eine_realisierung_hat_keinen_standardfehler_aber_keine_ausnahme():
    a, b = G.torus_kanten(5, 4)
    r = P.messreihe(a, b, 25, [0.5], 1, 3)
    assert np.isnan(r.se).all() and r.real == 1
    with pytest.raises(ValueError):
        P.messreihe(a, b, 25, [0.5], 0, 3)


def test_kleine_netze():
    assert len(Nz.regulaer(4, 3, 1)) == 6                    # K4
    assert len(Nz.barabasi_albert(5, 4, 1)) == 4
    e = Nz.erzeuge("gnp", 3, 1, k=2)
    assert e.shape[1] == 2
    m = NM.netz_messung("reg", 20, [0.3, 0.6], 4, 1, 2, k=4)
    assert m.N == 20 and m.k1 == 4.0 and m.k2 == 16.0 and m.t_het == pytest.approx(1 / 3)


def test_ungerades_produkt_n_mal_k():
    with pytest.raises(ValueError):
        Nz.erzeuge("reg", 501, 1, k=9)


def test_t_gitter_und_bereich():
    assert NM.t_gitter(0.1, 0.2)[0] == 0.1 and NM.t_gitter(0.1, 0.2)[-1] == 0.2 and len(NM.t_gitter(0.1, 0.2)) == C.NT_LIVE
    with pytest.raises(ValueError):
        NM.t_gitter(0.2, 0.2)
    assert ev.t_bereich(0.4, 0.55) == (0.4, 0.55) and ev.t_bereich(0.4, 0.4) == (0.4, 0.45) and ev.t_bereich(0.9, 0.1) == (0.9, 0.95)


def test_gitter_ohne_messung_ist_ehrlich_gemeldet():
    """8er-Torus mit L = 256 ist nicht gemessen: Quelle „fehlt“, keine Zahl; ein zu teurer Live-Lauf ohne Tabelle meldet „zu_teuer“."""
    a = ev.analysiere_gitter(256, 8, 0.2, 0.3, 50, 1)
    assert a.quelle == "fehlt" and a.reihe is None and a.hinweis
    b = ev.analysiere_gitter(48, 8, 0.2, 0.3, 100, 1)
    assert b.quelle == "zu_teuer" and b.reihe is None and b.kosten_s > C.LIVE_BUDGET_S


def test_nan_wird_nie_zu_null():
    assert ev.fmt(math.nan) == "–" and ev.fmt(None) == "–" and ev.fmt(0.0) == "0,000"
    k = P.kreuzung([], [], 0.5)
    assert math.isnan(k.t) and k.status == "nie"
    assert math.isnan(P.spannweite({5: k}))
    assert ev.vorzeichenwechsel([0.1, 0.2], [math.nan, -1.0]) is None


def test_formeln_randfaelle():
    import rna_formeln as F

    assert F.gleichung(1.0) == 0.0 and F.gleichung(0.2) == 0.0 and 0.99 < F.gleichung(20.0) < 1.0
    assert F.formel_S(F.gradverteilung_regulaer(2), 0.99) == 0.0          # Grad 2: κ = 2, nur bei T = 1 eine Riesenkomponente
    assert F.schwelle_baum(2.0, 4.0) == 1.0 and math.isinf(F.schwelle_baum(1.0, 1.0))
    with pytest.raises(ValueError):
        F.gradverteilung_zwei_grade(2)
    with pytest.raises(ValueError):
        F.T_aus_beta_gamma(0.2, 0.0)
