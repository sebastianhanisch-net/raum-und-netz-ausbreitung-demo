"""Zugriff auf die eingefrorenen Messungen (data/rna_tables.json, Erzeuger tools/rna_make_tables.py): Torus-Zellen, Netz-Graphen, BA über N."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import rna_constants as C
import rna_perkolation as P

PFAD = Path(__file__).resolve().parent / C.TABELLE_PFAD


@lru_cache(maxsize=1)
def tabellen() -> dict:
    """Die ganze JSON (leer, wenn die Datei fehlt: die App meldet das dann, statt abzustürzen)."""
    if not PFAD.exists():
        return {}
    return json.loads(PFAD.read_text(encoding="utf-8"))


def torus_zelle(art: int, L: int):
    """Die eingefrorene Zelle (Nachbarschaft, L) oder None."""
    for z in tabellen().get("torus", []):
        if z["art"] == art and z["L"] == L:
            return z
    return None


def reihe_aus_zelle(z) -> P.Reihe:
    """Wandelt eine Torus-Zelle in dieselbe Reihe um, die die Live-Rechnung liefert."""
    Ts = tuple(z["Ts"])
    se = np.array([[np.nan if x is None else x for x in row] for row in z["se"]], dtype=float)
    return P.Reihe(z["L"] * z["L"], (z["art"] // 2) * z["L"] * z["L"], z["real"], Ts, tuple(C.PCTS), np.array(z["p"]), se, np.array(z["mittel"]), np.array(z["zaehler"]))


def netz_block(profil: str, typ: str):
    """{'Ts': [...], 'graphen': [...]} der eingefrorenen Netze (profil '10k' oder '1k') oder None."""
    abschn = tabellen().get("netz" + profil)
    return None if not abschn else abschn["typen"].get(typ)


def netz_abschnitt(profil: str):
    return tabellen().get("netz" + profil)


def ba_n():
    return tabellen().get("ba_n")


def grad(a, key):
    """Werte `key` über alle Graphen eines Blocks (ohne fehlende)."""
    return np.array([g[key] for g in a["graphen"] if g.get(key) is not None], dtype=float)
