"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Knopf der Seitenleiste."""

import random
from dataclasses import dataclass

import streamlit as st

import mdl_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    stufen: tuple = ()          # erlaubte Werte (Auswahl und Stufenregler)


SETTING_SPECS = {
    "strecke_wahl": SettingSpec("strecke", str, C.DEFAULT_STRECKE, C.STRECKEN[0], C.STRECKEN[-1], C.STRECKEN),
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_STUFEN[0], C.N_STUFEN[-1], C.N_STUFEN),
    "sigma_slider": SettingSpec("sigma", float, C.DEFAULT_SIGMA, C.SIGMA_STUFEN[0], C.SIGMA_STUFEN[-1], C.SIGMA_STUFEN),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"strecke": "strecke_wahl", "n": "n_slider", "sigma_e": "sigma_slider", "seed": "seed_input"}


def einrasten(spec: SettingSpec, wert):
    """Wert aus der Adresszeile auf den erlaubten Bereich bringen; None, wenn er nicht passt."""
    try:
        wert = spec.caster(wert)
    except (ValueError, TypeError):
        return None
    if spec.stufen:
        if spec.caster is str:
            return wert if wert in spec.stufen else None
        if wert != wert:        # nan
            return None
        return min(spec.stufen, key=lambda s: abs(s - wert))
    if spec.lo is not None:
        wert = max(spec.lo, wert)
    if spec.hi is not None:
        wert = min(spec.hi, wert)
    return wert


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die erlaubten Werte begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = einrasten(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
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
    """Name des Presets, dessen Werte genau den aktuellen Einstellungen entsprechen, sonst None."""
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
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
