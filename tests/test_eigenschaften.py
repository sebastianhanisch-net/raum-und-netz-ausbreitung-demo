"""Eigenschaften des Kerns (DEMO-PLAYBOOK §5, ORACLE-PLAYBOOK §5): Monotonie in T und θ, Kantenzahlen, Reproduzierbarkeit, Kopplung der Münzen, Kostenzähler."""

import numpy as np
import pytest

import rna_constants as C
import rna_evaluation as ev
import rna_gitter as G
import rna_netz as Nz
import rna_netzmessung as NM
import rna_perkolation as P


def test_p_theta_waechst_mit_t_je_realisierung_weil_die_muenzen_gekoppelt_sind():
    """Gleiche Zufallszahlen für jedes T: die offenen Kanten bei T liegen in denen bei T' > T, also wachsen Cluster, P_θ und die unbedingte Endgröße."""
    a, b = G.torus_kanten(12, 4)
    Ts = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
    for r in range(10):
        u = P.muenzen(5, r, len(a))
        ks = [P.kennzahlen(P.realisierung_groessen(a, b, 144, u, T), 144) for T in Ts]
        for (p1, m1, z1), (p2, m2, z2) in zip(ks, ks[1:]):
            assert np.all(p2 >= p1 - 1e-15) and m2 >= m1 - 1e-15 and np.all(z2 >= z1 - 1e-15)


def test_p_theta_faellt_mit_theta_je_realisierung():
    a, b = G.torus_kanten(20, 4)
    for r in range(10):
        for T in (0.35, 0.5):
            p, _m, z = P.kennzahlen(P.realisierung_groessen(a, b, 400, P.muenzen(8, r, len(a)), T), 400)
            assert np.all(np.diff(p) <= 1e-15) and np.all(np.diff(z) <= 1e-15)


def test_mittel_der_reihe_fällt_mit_theta_und_kennzahlen_sind_konsistent():
    a, b = G.torus_kanten(16, 4)
    r = P.messreihe(a, b, 256, [0.3, 0.45, 0.55], 20, 3)
    assert np.all(np.diff(r.p, axis=1) <= 1e-15)
    assert np.all((r.p >= 0) & (r.p <= 1)) and np.all(r.mittel <= 1) and np.all(r.mittel >= 1 / 256)
    # bedingt >= unbedingt, wo definiert (wer im Ausbruch liegt, hat die größere Endgröße als der Mittelwert über alle Anfangsknoten)
    bed = r.bedingt(5)
    ok = ~np.isnan(bed)
    assert np.all(bed[ok] >= r.mittel[ok] - 1e-12)


def test_gleiche_eingabe_gleiche_zahlen_und_andere_seeds_andere():
    a, b = G.torus_kanten(10, 4)
    r1 = P.messreihe(a, b, 100, [0.4, 0.5], 10, 7)
    r2 = P.messreihe(a, b, 100, [0.4, 0.5], 10, 7)
    r3 = P.messreihe(a, b, 100, [0.4, 0.5], 10, 8)
    assert np.array_equal(r1.p, r2.p) and np.array_equal(r1.mittel, r2.mittel)
    assert not np.array_equal(r1.mittel, r3.mittel)


def test_offene_kanten_gleich_t_mal_kantenzahl_im_mittel():
    a, b = G.torus_kanten(30, 4)
    M = len(a)
    for T in (0.1, 0.5):
        anteil = np.mean([float((P.muenzen(11, r, M) < T).mean()) for r in range(20)])
        assert abs(anteil - T) < 4 * np.sqrt(T * (1 - T) / (20 * M))


def test_netz_gleicher_seed_gleicher_graph():
    for typ in Nz.NETZ_TYPEN:
        assert np.array_equal(Nz.erzeuge(typ, 100, 3), Nz.erzeuge(typ, 100, 3))
        assert not np.array_equal(Nz.erzeuge(typ, 100, 3), Nz.erzeuge(typ, 100, 4))


def test_netzmessung_ist_reproduzierbar_und_formel_waechst_mit_t():
    m1 = NM.netz_messung("reg", 300, NM.t_gitter(0.1, 0.25), 8, 5, 6)
    m2 = NM.netz_messung("reg", 300, NM.t_gitter(0.1, 0.25), 8, 5, 6)
    assert np.array_equal(m1.P, m2.P) and np.array_equal(m1.S, m2.S)
    assert np.all(np.diff(m1.S) >= -1e-12) and np.all(np.diff(m1.G) >= -1e-12)
    assert np.all(np.diff(m1.P) >= -1e-12)                       # gekoppelte Münzen: gemessenes P wächst mit T
    assert m1.k1 == 8.0 and m1.k2 == 64.0


def test_kostenzaehler_ist_monoton_und_stimmt_mit_dem_modell_ueberein():
    assert P.schaetze_sekunden(0, 0) == 0.0
    assert P.schaetze_sekunden(800, 800 * 8192) == pytest.approx(0.6e-3 * 800 + 0.12e-6 * 800 * 8192)
    assert P.kosten_reihe(8192, 16, 50) == pytest.approx(P.schaetze_sekunden(800, 800 * 8192))   # 4er, L = 64: etwa 1,3 s
    assert 1.2 < P.kosten_reihe(8192, 16, 50) < 1.4
    for M in (512, 8192, 36864):
        werte = [P.kosten_reihe(M, 16, r) for r in (10, 50, 100)]
        assert werte == sorted(werte)
    assert P.kosten_reihe(8000, 16, 50, "reg") > P.kosten_reihe(8000, 16, 50)           # das Erzeugen des Netzes kommt dazu


def test_zaehler_bestimmt_was_live_laeuft():
    assert P.erlaubt(G.kantenzahl(64, 4), C.NT_LIVE, 50) and not P.erlaubt(G.kantenzahl(64, 4), C.NT_LIVE, 100)
    assert P.erlaubt(G.kantenzahl(32, 4), C.NT_LIVE, 100) and P.erlaubt(G.kantenzahl(48, 8), C.NT_LIVE, 50) and not P.erlaubt(G.kantenzahl(48, 8), C.NT_LIVE, 100)


def test_worst_case_am_slider_maximum_haengt_nicht():
    """Der teuerste erlaubte Lauf (Timeout statt Zeit-Assertion): 4er L = 48 mit 100 Realisierungen, Netz N = 2000 mit 50, dazu die eingefrorene Ausweichung bei L = 64 mit 100."""
    import threading

    ergebnis = {}

    def lauf():
        ergebnis["a"] = ev.analysiere_gitter(48, 4, 0.05, 0.945, 100, 1)
        ergebnis["b"] = ev.analysiere_netz("reg", 2000, 0.05, 0.945, 50, 1)
        ergebnis["c"] = ev.analysiere_gitter(64, 4, 0.05, 0.945, 100, 1)

    t = threading.Thread(target=lauf, daemon=True)
    t.start()
    t.join(timeout=150)
    assert not t.is_alive(), "Worst-Case-Lauf hängt"
    assert ergebnis["a"].quelle == "live" and ergebnis["b"].quelle == "live"
    assert ergebnis["c"].quelle in ("eingefroren", "zu_teuer")       # 100 Realisierungen bei L = 64 liegen über dem Budget des Zählers
