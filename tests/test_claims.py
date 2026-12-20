"""Jede Zahl der README (Abschnitt „Befunde“ und Preset-Tabelle) wird hier mit ihren Voraussetzungen nachgerechnet (DEMO-PLAYBOOK §4).

Eingefrorene Messungen (data/rna_tables.json) sind bitgleich reproduzierbar (tests/test_tables.py); die Bänder unten sind darum eng und nur so breit wie die in der README
genannte Stellenzahl. Live-Läufe verwenden den Zufalls-Seed der Voreinstellung (35); sie hängen nur an Münzvergleichen und sind plattformunabhängig, die Formelwerte auf 4 Stellen."""

import math

import numpy as np
import pytest

import rna_constants as C
import rna_daten as D
import rna_evaluation as ev
import rna_formeln as F
import rna_perkolation as P

A = pytest.approx


def schwellen(art, niveau):
    return ev.tabelle_schwellen(art, niveau)


# ---------------------------------------------------------------- Gitter: Schwelle hängt an der Definition von „Ausbruch“
@pytest.mark.parametrize("L,erwartet", [(32, (0.3831, 0.4491, 0.4743, 0.4884)), (64, (0.4422, 0.4743, 0.4866, 0.4949)), (128, (0.4716, 0.4881, 0.4950, 0.4989)), (256, (0.4865, 0.4945, 0.4977, 0.5010))])
def test_4er_schwelle_niveau_halb_je_definition(L, erwartet):
    kz = schwellen(4, 0.5)[L]
    assert [kz[p].t for p in C.PCTS] == A(list(erwartet), abs=6e-5)


@pytest.mark.parametrize("L,erwartet", [(32, 0.1053), (64, 0.0528), (128, 0.0274), (256, 0.0145)])
def test_4er_spannweite_niveau_halb(L, erwartet):
    assert P.spannweite(schwellen(4, 0.5)[L]) == A(erwartet, abs=6e-5)


def test_spannweite_faellt_mit_l_und_halbiert_sich_etwa_bei_doppeltem_l():
    for art in (4, 8):
        sp = ev.spannweiten(art, 0.5)
        werte = [sp[L] for L in sorted(sp)]
        assert werte == sorted(werte, reverse=True)
        assert all(1.7 < a / b < 2.3 for a, b in zip(werte, werte[1:]))
    assert 0.38 < min(k.t for k in schwellen(4, 0.5)[32].values()) < 0.39 and 0.50 < max(k.t for k in schwellen(4, 0.5)[256].values()) < 0.51


@pytest.mark.parametrize("L,erwartet", [(32, (0.2233, 0.2376, 0.2455)), (64, (0.2372, 0.2446, 0.2497)), (128, (0.2443, 0.2476, 0.2504))])
def test_8er_schwelle_niveau_halb_fuer_5_20_50_prozent(L, erwartet):
    kz = schwellen(8, 0.5)[L]
    assert [kz[p].t for p in (5, 20, 50)] == A(list(erwartet), abs=6e-5)


@pytest.mark.parametrize("L,erwartet", [(32, 0.0560), (64, 0.0306), (128, 0.0153)])
def test_8er_spannweite_niveau_halb(L, erwartet):
    assert P.spannweite(schwellen(8, 0.5)[L]) == A(erwartet, abs=6e-5)


@pytest.mark.parametrize("L,erwartet", [(32, 0.3539), (64, 0.4184), (128, 0.4537), (256, 0.4734)])
def test_4er_einsatz_niveau_005_bei_5_prozent(L, erwartet):
    assert schwellen(4, 0.05)[L][5].t == A(erwartet, abs=6e-5)


def test_4er_einsatz_spannweite_ist_gut_zweieinhalbmal_so_gross_wie_die_schwelle_bei_l256():
    sp = ev.spannweiten(4, 0.05)
    assert sp[32] == A(0.2208, abs=6e-5) and schwellen(4, 0.05)[32][1].t == A(0.2280, abs=6e-5) and sp[64] == A(0.1315, abs=6e-5) and sp[128] == A(0.0746, abs=6e-5) and sp[256] == A(0.0431, abs=6e-5)
    assert sp[256] > 2.5 * ev.spannweiten(4, 0.5)[256]


def test_gleichung_liegt_unter_jeder_gemessenen_gitterschwelle():
    for art in (4, 8):
        for kz in schwellen(art, 0.5).values():
            assert all(k.t > 1 / art + 0.05 for k in kz.values())


def test_l256_bei_t_030_kein_ausbruch_und_unbedingt_fast_null():
    r = D.reihe_aus_zelle(D.torus_zelle(4, 256))
    j = r.Ts.index(0.3)
    assert r.p[j].tolist() == [0.0, 0.0, 0.0, 0.0] and math.isnan(r.bedingt(5)[j]) and r.mittel[j] == A(0.0001, abs=6e-5)
    assert F.gleichung(4 * 0.3) == A(0.3137, abs=6e-5)


# ---------------------------------------------------------------- Endgröße: Gleichung gegen bedingt und unbedingt
@pytest.mark.parametrize("art,L,bed,unb", [(4, 64, (0.525, 0.53), (0.575, 0.58)), (4, 128, (0.525, 0.53), (0.575, 0.58)), (4, 256, (0.525, 0.53), (0.575, 0.58)), (8, 64, (0.28, 0.285), None)])
def test_vorzeichenwechsel_der_gleichung_gegen_das_gitter(art, L, bed, unb):
    r = D.reihe_aus_zelle(D.torus_zelle(art, L))
    gl = [F.gleichung(art * t) for t in r.Ts]
    wb = ev.vorzeichenwechsel(r.Ts, [g - b if not math.isnan(b) else math.nan for g, b in zip(gl, r.bedingt(5))])
    wu = ev.vorzeichenwechsel(r.Ts, [g - u for g, u in zip(gl, r.mittel)])
    assert (wb == A(bed, abs=1e-9)) and (wu == (A(unb, abs=1e-9) if unb else None))


def test_l256_endgroesse_bei_t_052_und_060():
    r = D.reihe_aus_zelle(D.torus_zelle(4, 256))
    for T, g, b, u in ((0.52, 0.8173, 0.7964, 0.6342), (0.60, 0.8786, 0.9490, 0.9006)):
        j = r.Ts.index(T)
        assert (F.gleichung(4 * T), float(r.bedingt(5)[j]), float(r.mittel[j])) == A((g, b, u), abs=6e-5)


# ---------------------------------------------------------------- Netze
def zeile(profil, typ):
    return next(z for z in ev.netz_tabellenzeilen(profil) if z["typ"] == typ)


@pytest.mark.parametrize("typ,k2,einsatz,formel,gleichung,neg", [("reg", 64.0, 0.1449, 0.1456, 0.1282, 9), ("gnp", 71.7, 0.1288, 0.1286, 0.1286, 6), ("ba", 184.3, 0.0692, 0.0604, 0.1283, 0)])
def test_netze_n_10000_einsatz_formel_gleichung(typ, k2, einsatz, formel, gleichung, neg):
    z = zeile("10k", typ)
    assert z["k2"] == A(k2, abs=0.06)                                   # ⟨k²⟩ auf eine Dezimale
    assert (z["einsatz"], z["formel"], z["gleichung"]) == A((einsatz, formel, gleichung), abs=6e-5)
    assert z["negativ"] == neg and z["negativ"] + z["positiv"] == z["graphen"]


def test_ba_einsatz_liegt_bei_n_10000_in_allen_20_graphen_ueber_der_formel_um_0_0088():
    z = zeile("10k", "ba")
    assert z["graphen"] == 20 and z["positiv"] == 20 and z["diff"] == A(0.0088, abs=6e-5) and z["rel"] == A(14.5, abs=0.06)


def test_regulaer_und_gnp_bei_n_10000_liegen_nahe_an_der_formel():
    assert zeile("10k", "reg")["diff"] == A(-0.0007, abs=6e-5) and zeile("10k", "gnp")["diff"] == A(0.0002, abs=6e-5)
    assert abs(zeile("10k", "reg")["rel"]) < 1.0 and abs(zeile("10k", "gnp")["rel"]) < 1.0


@pytest.mark.parametrize("typ,diff,rel,pos", [("reg", -0.0154, -10.6, 0), ("gnp", -0.0123, -9.6, 0), ("ba", 0.0036, 5.1, 20)])
def test_netze_n_1000_einsatz_minus_formel(typ, diff, rel, pos):
    z = zeile("1k", typ)
    assert z["graphen"] == 20 and z["positiv"] == pos and z["diff"] == A(diff, abs=6e-5) and z["rel"] == A(rel, abs=0.06)
    assert z["k2"] == A({"reg": 64.0, "gnp": 72.0, "ba": 138.9}[typ], abs=0.06)


def test_verdikt_der_drei_verteilungen_nennt_gnp_gleich_innerhalb_der_messung():
    """G(n,p): Einsatz minus Gleichung liegt innerhalb zweier Standardfehler (README: „gleich“); regulär später, BA früher."""
    z = zeile("10k", "gnp")
    verg = ev.vergleich_verteilungen()
    assert abs(verg["G(n,p)"][1] - z["gleichung"]) <= 2 * verg["G(n,p)"][2]
    text = ev.verdict_gradverteilung(8.0, 64.0, 0.1456, 0.1447, z["gleichung"], verg)[1]
    assert "G(n,p): ⟨k²⟩ 71,7, Einsatz 0,1288 (gleich der Gleichung innerhalb der Messung (zwei Standardfehler))" in text
    assert "regulär: ⟨k²⟩ 64,0, Einsatz 0,1449 (später als die Gleichung)" in text
    assert "Barabási-Albert: ⟨k²⟩ 184,3, Einsatz 0,0692 (früher als die Gleichung)" in text


def test_hohes_zweites_moment_verschiebt_den_einsatz_nach_vorn_nur_bei_ba():
    e = {t: zeile("10k", t)["einsatz"] for t in ("reg", "gnp", "ba")}
    assert e["ba"] < 0.55 * e["gnp"] and abs(e["gnp"] - e["reg"]) < 0.02
    assert zeile("10k", "ba")["t_het"] < zeile("10k", "ba")["einsatz"] < zeile("10k", "ba")["gleichung"]


def test_ba_ueber_n_k2_waechst_t_het_faellt_einsatz_faellt_langsam():
    reihe = ev.ba_n_reihe()
    assert [r[0] for r in reihe] == list(C.BA_N_REIHE) and [r[4] for r in reihe] == [4, 4, 4, 2, 2]
    assert [r[1] for r in reihe] == A([140.9, 159.7, 185.5, 202.9, 226.4], abs=0.06)
    assert [r[2] for r in reihe] == A([0.0600, 0.0529, 0.0451, 0.0411, 0.0366], abs=6e-5)
    assert [r[3] for r in reihe] == A([0.0723, 0.0724, 0.0688, 0.0672, 0.0664], abs=6e-5)
    assert reihe[0][2] - reihe[-1][2] > 2 * (reihe[0][3] - reihe[-1][3])


def test_pearson_k2_gegen_einsatz_bei_ba_n_10000_ist_negativ():
    assert ev.pearson_ba_k2_einsatz() == A(-0.699, abs=1.5e-3)
    blk = D.netz_block("10k", "ba")
    assert D.grad(blk, "k1").mean() == A(7.9968, abs=6e-5) and float(np.std(D.grad(blk, "einsatz"), ddof=1)) == A(0.00088, abs=6e-6)


# ---------------------------------------------------------------- Gegenfall
def test_poisson_formel_gleich_gleichung_auf_dem_ganzen_raster():
    assert ev.max_abstand_poisson(8) < 1e-9 and ev.max_abstand_poisson(5) < 1e-9 and ev.max_abstand_poisson(16) < 1e-9


def test_gegenfall_c8_beta_02_gamma_1():
    g = ev.gegenfall(8, 0.2, 1.0)
    assert g["T"] == A(1 / 6)
    assert (g["gleichung"], g["poisson"], g["verwechslung"], g["regulaer"], g["zwei"]) == A((0.4544, 0.4544, 0.6420, 0.3470, 0.4498), abs=6e-5)
    assert g["k2_poisson"] == A(72.0, abs=1e-9) and g["k2_regulaer"] == 64.0 and g["k2_zwei"] == A(72.0, abs=1e-9)


def test_zwei_grade_netz_gleiche_schwelle_wie_poisson_aber_andere_kurve_bis_0_009():
    pk = F.gradverteilung_zwei_grade(8)
    assert F.schwelle_baum(*F.momente(pk)) == A(0.125)
    ts = [round(0.02 * i, 2) for i in range(4, 40)]
    assert max(abs(F.formel_S(pk, t) - F.gleichung(8 * t)) for t in ts) == A(0.0090, abs=6e-5)


def test_gleichung_geschlossene_form_beim_niveau():
    assert F.gleichung_T_bei_niveau(8.0, 0.05) == A(0.1282, abs=6e-5) and schwellen(4, 0.5)[64][5].t > F.schwelle_mittelfeld(4)


# ---------------------------------------------------------------- Live-Läufe der Presets (Zufalls-Seed 35)
@pytest.mark.parametrize("name,erwartet", [("Gitter 4er, L = 64 (live)", (0.4426, 0.4752, 0.4878, 0.4955)), ("Gitter 8er, L = 48 (live)", (0.2091, 0.2323, 0.2433, 0.2489))])
def test_live_gitter_preset_schwellen(name, erwartet):
    p = C.PRESETS[name]
    a = ev.analysiere_gitter(p["l"], p["nb"], p["tlo"], p["thi"], p["gr"], p["seed"])
    assert a.quelle == "live"
    kz = P.schwellen(a.reihe, p["nv"])
    assert [kz[q].t for q in C.PCTS] == A(list(erwartet), abs=6e-5)


@pytest.mark.parametrize("name,k2,einsatz,formel,gleichung", [("Netz regulär, N = 1000 (live)", 64.0, 0.1274, 0.1456, 0.1282), ("Netz Barabási-Albert, N = 1000 (live)", 133.2, 0.0744, 0.0716, 0.1287),
                                                                  ("Gegenfall: G(n,p), c = 8", 73.0, 0.1152, 0.1274, 0.1273)])
def test_live_netz_preset(name, k2, einsatz, formel, gleichung):
    p = C.PRESETS[name]
    m = ev.analysiere_netz(p["nt"], p["nn"], p["ntlo"], p["nthi"], p["nr"], p["seed"]).live
    assert m.k2 == A(k2, abs=0.06)
    assert (m.einsatz.t, m.formel_einsatz, m.gleichung_einsatz) == A((einsatz, formel, gleichung), abs=6e-5)


def test_standardfehler_der_torus_kreuzungen_liegen_zwischen_0_0002_und_0_0011():
    se = [k.se for art in (4, 8) for niveau in (0.5, 0.05) for kz in schwellen(art, niveau).values() for k in kz.values() if k.status == "ok"]
    assert round(min(se), 4) == 0.0002 and round(max(se), 4) == 0.0011


def test_spannweiten_verhaeltnisse_4er_niveau_halb():
    sp = ev.spannweiten(4, 0.5)
    assert [sp[a] / sp[b] for a, b in ((32, 64), (64, 128), (128, 256))] == A([1.99, 1.93, 1.88], abs=0.006)
