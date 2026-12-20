"""Verdikte als reine Funktionen: Zahlen von Hand gesetzt, Art (info/warning/success) und jede Zahl im Text geprüft; zum Schluss je Preset die Verdikt-Zeile aus dem Kern."""

import math

import pytest

import rna_constants as C
import rna_evaluation as ev
import rna_perkolation as P


def kr(t, status="ok"):
    return P.Kreuzung(t=t, se=0.001, status=status)


# ---------------------------------------------------------------- Verdikt 1
def test_schwelle_spanne_gross_ist_warnung_mit_allen_zahlen():
    kreuz = {1: kr(0.40), 5: kr(0.45), 20: kr(0.50), 50: kr(0.52)}
    art, text = ev.verdict_schwelle(64, 4, 0.5, kreuz, "live, 50 Realisierungen je T")
    assert art == "warning"
    for teil in ("L = 64", "4er", "Niveau 0,50", "0,400 (θ = 1 %)", "0,520 (θ = 50 %)", "Spannweite 0,120", "die Gleichung sagt 0,250", "live, 50 Realisierungen je T"):
        assert teil in text, teil


def test_schwelle_spanne_klein_ist_info_und_die_grenze_liegt_bei_0_03():
    assert ev.verdict_schwelle(256, 4, 0.5, {1: kr(0.48), 50: kr(0.4999)}, "q")[0] == "info"
    assert ev.verdict_schwelle(256, 4, 0.5, {1: kr(0.48), 50: kr(0.5101)}, "q")[0] == "warning"
    assert ev.verdict_schwelle(256, 4, 0.5, {1: kr(0.48), 50: kr(0.5099)}, "q")[0] == "info"


def test_schwelle_fehlende_kreuzung_wird_genannt_und_nie_als_zahl_ausgegeben():
    art, text = ev.verdict_schwelle(64, 4, 0.5, {1: kr(0.4), 5: kr(math.nan, "nie"), 20: kr(math.nan, "schon_darueber")}, "q")
    assert art == "warning" and "θ = 5 %" in text and "θ = 20 %" in text and "nan" not in text and "0,400" not in text


def test_schwelle_leer_und_einzeln():
    assert ev.verdict_schwelle(16, 4, 0.5, {}, "q")[0] == "warning"
    art, text = ev.verdict_schwelle(16, 4, 0.5, {50: kr(0.5)}, "q")
    assert art == "info" and "mindestens zwei" in text and "0,500" in text


# ---------------------------------------------------------------- Verdikt 2
def test_endgroesse_beide_vorzeichen_und_wechsel():
    art, text = ev.verdict_endgroesse(0.52, 0.64, 0.55, 0.70, 5, 4, 64, (0.52, 0.525), (0.57, 0.575))
    assert art == "info"
    for teil in ("L = 64", "4er", "T = 0,520", "Gleichung 0,640", "unbedingt 0,550", "bedingt (nur Cluster ab θ = 5 %) 0,700", "gegen bedingt unter", "gegen unbedingt über",
                 "zwischen T = 0,520 und 0,525", "zwischen T = 0,570 und 0,575"):
        assert teil in text, teil


def test_endgroesse_ohne_ausbruch_ist_nicht_definiert_statt_null():
    _a, text = ev.verdict_endgroesse(0.30, 0.0, 0.003, math.nan, 5, 4, 64, None, None)
    assert "bedingt nicht definiert" in text and "gegen bedingt nicht definiert" in text and "im gemessenen Bereich nicht" in text and "nan" not in text


def test_richtung_gleich_innerhalb_der_toleranz():
    assert ev._richtung(0.5, 0.5004) == "gleich" and ev._richtung(0.5, 0.4) == "über" and ev._richtung(0.4, 0.5) == "unter" and ev._richtung(0.5, math.nan) == "nicht definiert"


def test_vorzeichenwechsel_erstes_intervall_nan_wird_uebersprungen():
    assert ev.vorzeichenwechsel([1, 2, 3, 4], [0.1, -0.1, 0.2, -0.2]) == (1.0, 2.0)
    assert ev.vorzeichenwechsel([1, 2, 3], [-0.1, -0.2, -0.3]) is None
    assert ev.vorzeichenwechsel([1, 2, 3], [0.1, math.nan, -0.3]) is None
    assert ev.vorzeichenwechsel([1, 2], [0.1, 0.0]) == (1.0, 2.0)


# ---------------------------------------------------------------- Verdikt 3
def test_netz_einzelner_graph_nennt_alle_zahlen_und_die_prozent():
    art, text = ev.verdict_netz("reg", 1000, 0.1300, 0.1456, 0.1266, 64.0, 50, "live", "REFTEXT")
    assert art == "info"
    for teil in ("regulär", "N = 1000", "⟨k²⟩ = 64,0", "Einsatz 0,1300", "Formel 0,1456", "Gleichung 0,1266", "Einsatz minus Formel -0,0156 (-10,7 % der Formel)", "Einsatz minus Gleichung 0,0034", "REFTEXT"):
        assert teil in text, teil
    assert "REFTEXT" not in ev.verdict_netz("reg", 10000, 0.13, 0.1456, 0.1266, 64.0, 50, "q", "REFTEXT")[1]


def test_netz_ohne_kreuzung_ist_warnung():
    art, text = ev.verdict_netz("ba", 1000, math.nan, 0.06, 0.1266, 200.0, 50, "q")
    assert art == "warning" and "0,0600" in text and "nan" not in text


def test_netz_gemittelt():
    art, text = ev.verdict_netz_gemittelt("ba", 10000, 0.0692, 0.0604, 0.1266, 20, 0, 100)
    assert art == "info"
    for teil in ("Mittel über 20 Graphen", "100 Realisierungen", "Einsatz 0,0692", "Formel 0,0604", "Gleichung 0,1266", "0,0088", "14,6 %", "negativ in 0 von 20"):
        assert teil in text, teil


# ---------------------------------------------------------------- Verdikt 4 und 5
def test_gradverteilung_nennt_beide_richtungen_und_keine_regel():
    art, text = ev.verdict_gradverteilung(8.0, 64.0, 0.1456, 0.1447, 0.1266, {"regulär": (64.0, 0.1447), "Barabási-Albert": (185.0, 0.0692)})
    assert art == "info"
    for teil in ("⟨k⟩ = 8,0", "⟨k²⟩ = 64,0", "Poisson: 72", "Einsatz der Formel 0,1456", "gemessen 0,1447", "keine Regel", "regulär: ⟨k²⟩ 64,0, Einsatz 0,1447 (später als die Gleichung)",
                 "Barabási-Albert: ⟨k²⟩ 185,0, Einsatz 0,0692 (früher als die Gleichung)"):
        assert teil in text, teil
    assert "keine Regel" not in ev.verdict_gradverteilung(8.0, 64.0, 0.1456, 0.1447, 0.1266, {})[1]


def test_gradverteilung_gleich_innerhalb_zweier_standardfehler():
    verg = {"nah": (72.0, 0.1268, 0.0002), "fern": (64.0, 0.1272, 0.0002), "fruehe": (185.0, 0.1260, 0.0002)}
    text = ev.verdict_gradverteilung(8.0, 64.0, 0.1456, 0.1447, 0.1266, verg)[1]
    assert "nah: ⟨k²⟩ 72,0, Einsatz 0,1268 (gleich der Gleichung innerhalb der Messung (zwei Standardfehler))" in text
    assert "fern: ⟨k²⟩ 64,0, Einsatz 0,1272 (später als die Gleichung)" in text
    assert "fruehe: ⟨k²⟩ 185,0, Einsatz 0,1260 (früher als die Gleichung)" in text


def test_gegenfall_formel_gleich_gleichung_ist_formel_gegen_formel():
    art, text = ev.verdict_gegenfall(8, 1 / 6, 0.4538, 0.4538, 0.4300)
    assert art == "success"
    for teil in ("c = 8", "T = 0,167", "Formel 0,4538", "Gleichung 0,4538", "kein Unterschied", "Formel gegen Formel, keine Messung", "regulär mit Grad 8: Formel 0,4300", "-0,024"):
        assert teil in text, teil
    assert "kein Unterschied" not in ev.verdict_gegenfall(8, 0.2, 0.46, 0.45, 0.4)[1]


def test_verwechslung_zeile():
    zeile = ev.zeile_verwechslung(8, 0.2, 1.0, 0.2 / 1.2, 0.454, 0.642, 0.454)
    for teil in ("T = β/(β+γ) = 0,167", "β = 0,20", "γ = 1,00", "R0 = ⟨k⟩T = 1,333", "gibt 0,454", "R0 = β⟨k⟩ = 1,600", "(Verwechslung) 0,642", "G(n,p) 0,454"):
        assert teil in zeile, teil


def test_fmt_komma_und_nan():
    assert ev.fmt(0.123456, 2) == "0,12" and ev.fmt(math.nan) == "–" and ev.fmt(None) == "–" and ev.prozent(12.34) == "12,3 %"


# ---------------------------------------------------------------- Zeile je Preset (Kern, nicht Streamlit)
@pytest.mark.parametrize("name", [n for n in C.PRESETS if n.startswith("Gitter")])
def test_gitter_preset_gibt_ein_verdikt_mit_allen_vier_definitionen(name):
    p = C.PRESETS[name]
    a = ev.analysiere_gitter(p["l"], p["nb"], p["tlo"], p["thi"], p["gr"], p["seed"])
    assert a.reihe is not None and a.quelle in ("live", "eingefroren")
    kreuz = {k: v for k, v in P.schwellen(a.reihe, p["nv"]).items() if ev.theta_erlaubt(k, p["l"])}
    assert set(kreuz) == set(C.PCTS) and all(k.status == "ok" for k in kreuz.values()), {k: v.status for k, v in kreuz.items()}
    art, text = ev.verdict_schwelle(p["l"], p["nb"], p["nv"], kreuz, ev.quelle_text(a))
    assert art in ("info", "warning") and f"L = {p['l']}" in text and f"{p['nb']}er" in text


@pytest.mark.parametrize("name", [n for n in C.PRESETS if n.startswith("Netz") or n.startswith("Gegenfall")])
def test_netz_preset_kreuzt_das_niveau_im_gewaehlten_bereich(name):
    p = C.PRESETS[name]
    a = ev.analysiere_netz(p["nt"], p["nn"], p["ntlo"], p["nthi"], p["nr"], p["seed"])
    assert a.quelle == "live" and not math.isnan(a.live.einsatz.t), (name, a.quelle)
    assert p["ntlo"] < a.live.einsatz.t < p["nthi"]
