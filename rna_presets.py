"""Permalink (Begrenzen, Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Zwei Familien von Reglern (Gitter: Experimente 1 und 2; Netz: Experimente 3 bis 5) stehen nebeneinander; gemeinsam sind nur die Presets und der Zufalls-Seed.
Ein Regler mit festen Auswahlwerten (`options`) rastet beim Laden aus der Adresszeile auf den nächsten erlaubten Wert ein, damit kein Wert außerhalb der Auswahl in den Zustand kommt."""

import random
from dataclasses import dataclass

import streamlit as st

import rna_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None
    step: float | None = None


SETTING_SPECS = {
    "g_l": SettingSpec("l", int, C.DEFAULTS["l"], min(C.L_OPTIONEN), max(C.L_OPTIONEN), options=C.L_OPTIONEN),
    "g_art": SettingSpec("nb", int, C.DEFAULTS["nb"], 4, 8, options=C.ARTEN),
    "g_theta": SettingSpec("th", int, C.DEFAULTS["th"], min(C.PCTS), max(C.PCTS), options=C.PCTS),
    "g_niveau": SettingSpec("nv", float, C.DEFAULTS["nv"], min(C.NIVEAUS), max(C.NIVEAUS), options=C.NIVEAUS),
    "g_t_lo": SettingSpec("tlo", float, C.DEFAULTS["tlo"], C.T_SLIDER[0], C.T_SLIDER[1] - C.T_SLIDER[2], step=C.T_SLIDER[2]),
    "g_t_hi": SettingSpec("thi", float, C.DEFAULTS["thi"], C.T_SLIDER[0] + C.T_SLIDER[2], C.T_SLIDER[1], step=C.T_SLIDER[2]),
    "g_real": SettingSpec("gr", int, C.DEFAULTS["gr"], C.REAL_MIN, C.REAL_MAX, step=C.REAL_STEP),
    "g_t_end": SettingSpec("te", float, C.DEFAULTS["te"], C.T_SLIDER[0], C.T_SLIDER[1], step=C.T_SLIDER[2]),
    "n_typ": SettingSpec("nt", str, C.DEFAULTS["nt"], options=("reg", "gnp", "ba")),
    "n_n": SettingSpec("nn", int, C.DEFAULTS["nn"], min(C.NETZ_N_OPTIONEN), max(C.NETZ_N_OPTIONEN), options=C.NETZ_N_OPTIONEN),
    "n_t_lo": SettingSpec("ntlo", float, C.DEFAULTS["ntlo"], C.T_SLIDER[0], C.T_SLIDER[1] - C.T_SLIDER[2], step=C.T_SLIDER[2]),
    "n_t_hi": SettingSpec("nthi", float, C.DEFAULTS["nthi"], C.T_SLIDER[0] + C.T_SLIDER[2], C.T_SLIDER[1], step=C.T_SLIDER[2]),
    "n_real": SettingSpec("nr", int, C.DEFAULTS["nr"], C.REAL_MIN, C.REAL_MAX, step=C.REAL_STEP),
    "e_c": SettingSpec("c", int, C.DEFAULTS["c"], C.C_MIN, C.C_MAX, step=1),
    "e_beta": SettingSpec("be", float, C.DEFAULTS["be"], C.BETA[0], C.BETA[1], step=C.BETA[2]),
    "e_gamma": SettingSpec("ga", float, C.DEFAULTS["ga"], C.GAMMA[0], C.GAMMA[1], step=C.GAMMA[2]),
    "seed_input": SettingSpec("seed", int, C.DEFAULTS["seed"], 0, C.SEED_MAX),
}
PRESET_KEYS = {spec.url_param: state_key for state_key, spec in SETTING_SPECS.items()}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def einrasten(spec: SettingSpec, value):
    """Begrenzt auf die Reglergrenzen und rastet auf den nächsten erlaubten Wert bzw. das Schrittraster ein."""
    if spec.options is not None:
        if spec.caster is str:
            return value if value in spec.options else spec.default
        return min(spec.options, key=lambda o: abs(o - value))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    if spec.step and spec.caster is float:
        value = round(round((value - spec.lo) / spec.step) * spec.step + spec.lo, 6)
        value = min(spec.hi, max(spec.lo, value))
    elif spec.step and spec.caster is int and spec.lo is not None:
        value = int(round((value - spec.lo) / spec.step) * spec.step + spec.lo)
        value = min(spec.hi, max(spec.lo, value))
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt und auf erlaubte Werte eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            st.session_state[state_key] = einrasten(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos: jeder Regler aus SETTING_SPECS wird verglichen)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden (setzt alle Regler):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
