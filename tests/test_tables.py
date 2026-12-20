"""Eingefrorene Messungen (data/rna_tables.json): Aufbau, Monotonie durch gekoppelte Münzen, Zufalls-Seeds paarweise verschieden, Stichprobe bitgleich neu gerechnet.

Die Zahlen selbst (Schwellen, Einsatz, Spannweiten) prüft tests/test_claims.py gegen die README."""

import math

import numpy as np
import pytest

import rna_constants as C
import rna_daten as D
import rna_make_tables as MT
import rna_perkolation as P


@pytest.fixture(scope="module")
def tab():
    d = D.tabellen()
    assert d, "data/rna_tables.json fehlt oder ist leer: python tools/rna_make_tables.py --abschnitt torus|netz1k|netz10k|ba_n"
    return d


def test_aufbau_und_zellen_je_art(tab):
    assert tab["version"] == MT.VERSION
    zellen = {(z["art"], z["L"]) for z in tab["torus"]}
    assert zellen == {(art, L) for art, Ls in C.L_FROZEN_JE_ART.items() for L in Ls}
    for z in tab["torus"]:
        assert z["real"] == MT.TORUS_REAL[z["art"]][z["L"]]
        n_t = len(z["Ts"])
        assert np.asarray(z["p"]).shape == (n_t, len(C.PCTS)) and np.asarray(z["mittel"]).shape == (n_t,)
        assert z["Ts"] == sorted(z["Ts"]) and len(set(z["Ts"])) == n_t


def test_p_und_mittel_wachsen_mit_t_exakt_wegen_gekoppelter_muenzen(tab):
    for z in tab["torus"]:
        p, m, zz = np.asarray(z["p"]), np.asarray(z["mittel"]), np.asarray(z["zaehler"])
        assert np.all(np.diff(p, axis=0) >= 0) and np.all(np.diff(m) >= 0) and np.all(np.diff(zz, axis=0) >= 0), (z["art"], z["L"])
        assert np.all((p >= 0) & (p <= 1)) and np.all(m <= 1) and np.all(m >= 1 / (z["L"] ** 2))
        assert np.all(np.diff(p, axis=1) <= 0)                      # größeres θ: kleineres P


def test_netz_p_waechst_mit_t_und_einsatz_liegt_im_raster(tab):
    for profil in ("10k", "1k"):
        for typ, blk in tab["netz" + profil]["typen"].items():
            assert blk["Ts"] == sorted(blk["Ts"])
            for g in blk["graphen"]:
                assert np.all(np.diff(np.asarray(g["P"])) >= 0) and 0 <= min(g["P"]) and max(g["P"]) <= 1
                assert g["einsatz"] is None or blk["Ts"][0] < g["einsatz"] <= blk["Ts"][-1]
                assert g["einsatz25"] is None or g["einsatz"] is None or g["einsatz25"] > g["einsatz"]
                assert g["k1"] == pytest.approx(2 * g["kanten"] / tab["netz" + profil]["N"])


def test_zufalls_seeds_der_messung_sind_paarweise_verschieden(tab):
    seeds = [z["seed"] for z in tab["torus"]]
    assert len(set(seeds)) == len(seeds)
    basen = {tab["netz10k"]["basis"], tab["netz1k"]["basis"], hex(C.SEED_MESSEN_GITTER), hex(C.SEED_MESSEN_BA_N)}
    assert len(basen) == 4


def test_zaehlerbereiche_der_realisierungen_ueberlappen_nicht():
    """Realisierung r nutzt die Zähler r M + 1 bis (r + 1) M: bei gleichem Zufalls-Seed nie dieselbe Zufallszahl zweimal."""
    M = 1000
    bereiche = [(r * M + 1, (r + 1) * M) for r in range(100)]
    for (a1, b1), (a2, b2) in zip(bereiche, bereiche[1:]):
        assert b1 < a2
    u0, u1 = P.muenzen(5, 0, 50), P.muenzen(5, 1, 50)
    assert len(set(u0.tolist()) | set(u1.tolist())) == 100


def test_stichprobe_der_kleinen_zellen_ist_bitgleich_neu_gerechnet():
    fehler = MT.pruefe(voll=False, nur_kleine=True)
    assert fehler == [], fehler


def test_ba_n_reihe_hat_alle_groessen(tab):
    ba = tab["ba_n"]
    assert [e["N"] for e in ba["reihe"]] == list(C.BA_N_REIHE)
    for e in ba["reihe"]:
        assert len(e["graphen"]) == MT.BA_N_GRAPHEN[e["N"]]
        assert all(g["kanten"] == C.BA_M * (e["N"] - C.BA_M) for g in e["graphen"])
    k2 = [np.mean([g["k2"] for g in e["graphen"]]) for e in ba["reihe"]]
    assert k2 == sorted(k2) and not any(math.isnan(x) for x in k2)               # ⟨k²⟩ wächst mit N (Hubs)
