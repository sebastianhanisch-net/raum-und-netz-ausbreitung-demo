"""Presets und Permalink: Vollständigkeit, gültige Werte, jede Einstellung im Reglerbereich, Einrasten ungültiger Adresswerte, jedes Preset im Kostenzähler."""

import pytest

import rna_constants as C
import rna_evaluation as ev
import rna_gitter as G
import rna_perkolation as P
import rna_presets as RP


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(RP.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds_or_options():
    for name, preset in C.PRESETS.items():
        for key, state_key in RP.PRESET_KEYS.items():
            spec = RP.SETTING_SPECS[state_key]
            v = preset[key]
            if spec.options is not None:
                assert v in spec.options, (name, key, v)
            else:
                assert spec.lo <= v <= spec.hi, (name, key, v)


def test_setting_specs_cover_every_preset_key_and_defaults_match():
    assert set(RP.PRESET_KEYS.values()) == set(RP.SETTING_SPECS)
    for key, state_key in RP.PRESET_KEYS.items():
        assert RP.SETTING_SPECS[state_key].default == C.DEFAULTS[key], key


def test_kein_preset_gleicht_dem_anderen():
    """Zwei Presets mit gleichen Werten könnten nie beide hervorgehoben sein (`aktives_preset` liefert das erste)."""
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


def test_einrasten_klemmt_und_rastet_auf_optionen():
    spec = RP.SETTING_SPECS["g_t_lo"]
    assert RP.einrasten(spec, spec.hi + 1) == pytest.approx(spec.hi) and RP.einrasten(spec, spec.lo - 1) == pytest.approx(spec.lo)
    assert RP.einrasten(spec, 0.4137) == pytest.approx(0.415)
    spec_l = RP.SETTING_SPECS["g_l"]
    assert RP.einrasten(spec_l, 63) in spec_l.options and RP.einrasten(spec_l, 10 ** 6) == max(spec_l.options)
    assert RP.einrasten(RP.SETTING_SPECS["n_typ"], "xyz") == RP.SETTING_SPECS["n_typ"].default


@pytest.mark.parametrize("name", [n for n in C.PRESETS if "live" in n])
def test_live_presets_liegen_im_budget_des_kostenzaehlers(name):
    p = C.PRESETS[name]
    if name.startswith("Gitter"):
        assert P.erlaubt(G.kantenzahl(p["l"], p["nb"]), C.NT_LIVE, p["gr"])
        assert p["l"] in C.L_LIVE
    else:
        assert ev.netz_kosten(p["nt"], p["nn"], C.NT_LIVE, p["nr"]) <= C.LIVE_BUDGET_S
        assert p["nn"] in C.NETZ_N_LIVE


def test_eingefrorenes_preset_hat_eine_messung():
    p = C.PRESETS["Gitter 4er, L = 256 (eingefroren)"]
    a = ev.analysiere_gitter(p["l"], p["nb"], p["tlo"], p["thi"], p["gr"], p["seed"])
    assert a.quelle == "eingefroren" and a.reihe is not None and a.reihe.real == 100
