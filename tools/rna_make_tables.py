"""Erzeugt data/rna_tables.json: die eingefrorenen Messungen (Torus bis L = 256, Netze N = 10^4, Netze N = 1000, BA über N).

Alles rechnet mit dem Kern der App (rna_perkolation, rna_netzmessung, rna_netz): SplitMix64, zählerbasiert, kein numpy-Zufall. Gleiche Zufalls-Seeds, gleiche Zahlen (Bitgleichheit der Münzen,
Ganzzahl-Clustergrößen; die Mittel sind Summen ganzer Zahlen durch N, also auf jeder Plattform gleich).

Aufruf (Python des Test-venv, aus dem Ordner der Demo):
  python tools/rna_make_tables.py --abschnitt torus|netz10k|netz1k|ba_n   (rechnet einen Abschnitt neu und schreibt ihn in die JSON; Minuten)
  python tools/rna_make_tables.py --check                                (rechnet je Zelle eine Stichprobe von drei T-Werten bzw. Graph 0 neu und vergleicht exakt)
  python tools/rna_make_tables.py --check --voll                         (rechnet alles neu und vergleicht; so lange wie das Erzeugen)
Nur ein Rechenprozess; nichts wird gepusht oder installiert."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import rna_constants as C  # noqa: E402
import rna_gitter as G  # noqa: E402
import rna_netzmessung as NM  # noqa: E402
import rna_perkolation as P  # noqa: E402
from rna_strom import ableiten  # noqa: E402

PFAD = ROOT / C.TABELLE_PFAD
VERSION = 1

# Realisierungen je T und Größe (Torus)
TORUS_REAL = {4: {32: 800, 64: 400, 128: 200, 256: 100}, 8: {32: 800, 64: 400, 128: 200}}


def torus_T(art: int):
    if art == 4:
        t = np.concatenate([np.arange(0.20, 0.6001, 0.005), np.arange(0.48, 0.5101, 0.0025)])
    else:
        t = np.concatenate([np.arange(0.08, 0.3401, 0.005), np.arange(0.235, 0.2601, 0.0025)])
    return [float(x) for x in np.unique(np.round(t, 5))]


# Netze: Graphen je Typ, Realisierungen, T-Gitter (feines Raster 0,0025 an den Kreuzungen von Niveau 0,05 und 0,25)
NETZ_10K = {"reg": 10, "gnp": 10, "ba": 20}
NETZ_1K = {"reg": 20, "gnp": 20, "ba": 20}
NETZ_REAL = 100


def netz_T(profil: str, typ: str):
    if profil == "10k":
        if typ == "reg":
            g = list(np.arange(0.135, 0.16001, 0.0025)) + [0.18, 0.20]
        elif typ == "gnp":
            g = list(np.arange(0.115, 0.14751, 0.0025)) + [0.15, 0.17, 0.20, 0.25]
        else:
            g = list(np.arange(0.055, 0.08001, 0.0025)) + [0.09] + list(np.arange(0.10, 0.11251, 0.0025)) + [0.12, 0.15]
    else:
        if typ == "reg":
            g = list(np.arange(0.10, 0.2201, 0.005))
        elif typ == "gnp":
            g = list(np.arange(0.09, 0.2101, 0.005))
        else:
            g = list(np.arange(0.05, 0.1501, 0.005))
    return [float(x) for x in np.unique(np.round(g, 5))]


BA_N_GRAPHEN = {1000: 4, 3000: 4, 10000: 4, 30000: 2, 100000: 2}
BA_N_REAL = 50
BA_N_T = [float(x) for x in np.round(np.arange(0.05, 0.0901, 0.005), 5)]


def _num(x):
    """JSON-fähig: nan -> None, numpy -> Python."""
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _liste(arr):
    return np.asarray(arr, dtype=float).tolist()


# ---------------------------------------------------------------- Torus
def torus_zelle(art: int, L: int, real: int, Ts=None, seed=None):
    Ts = torus_T(art) if Ts is None else Ts
    seed = ableiten(C.SEED_MESSEN_GITTER, art, L) if seed is None else seed
    a, b = G.torus_kanten(L, art)
    r = P.messreihe(a, b, L * L, Ts, real, seed, pcts=C.PCTS)
    return {"art": art, "L": L, "real": real, "seed": hex(seed), "Ts": list(Ts), "p": _liste(r.p), "se": _liste(r.se),
            "mittel": _liste(r.mittel), "zaehler": _liste(r.zaehler)}


def abschnitt_torus():
    zellen = []
    t0 = time.perf_counter()
    for art, plan in TORUS_REAL.items():
        for L, real in plan.items():
            zellen.append(torus_zelle(art, L, real))
            print(f"  Torus {art}er L = {L}: {real} Realisierungen, {len(zellen[-1]['Ts'])} T-Werte, bis jetzt {time.perf_counter() - t0:.0f} s", flush=True)
    return zellen


# ---------------------------------------------------------------- Netze
def netz_graph(profil: str, typ: str, g: int, N: int, Ts=None, real=NETZ_REAL, basis=None):
    basis = (C.SEED_MESSEN_NETZ_10K if profil == "10k" else C.SEED_MESSEN_NETZ_1K) if basis is None else basis
    Ts = netz_T(profil, typ) if Ts is None else Ts
    m = NM.netz_messung(typ, N, Ts, real, NM.graph_seed(basis, typ, g), NM.muenz_seed(basis, typ, g))
    return {"k1": m.k1, "k2": m.k2, "t_het": m.t_het, "einsatz": _num(m.einsatz.t), "einsatz25": _num(m.einsatz25.t),
            "formel_einsatz": m.formel_einsatz, "formel_einsatz25": m.formel_einsatz25, "gleichung_einsatz": m.gleichung_einsatz,
            "gleichung_einsatz25": m.gleichung_einsatz25, "kanten": m.kanten, "P": _liste(m.P), "S": _liste(m.S)}


def abschnitt_netz(profil: str):
    N = 10000 if profil == "10k" else 1000
    plan = NETZ_10K if profil == "10k" else NETZ_1K
    out = {"N": N, "real": NETZ_REAL, "basis": hex(C.SEED_MESSEN_NETZ_10K if profil == "10k" else C.SEED_MESSEN_NETZ_1K), "typen": {}}
    t0 = time.perf_counter()
    for typ, n_graphen in plan.items():
        Ts = netz_T(profil, typ)
        graphen = []
        for g in range(n_graphen):
            graphen.append(netz_graph(profil, typ, g, N, Ts))
            print(f"  Netz {profil} {typ} Graph {g}: Einsatz {graphen[-1]['einsatz']}, Formel {graphen[-1]['formel_einsatz']:.4f}, bis jetzt {time.perf_counter() - t0:.0f} s", flush=True)
        out["typen"][typ] = {"Ts": Ts, "graphen": graphen}
    return out


# ---------------------------------------------------------------- BA über N
def ba_n_graph(N: int, g: int, Ts=None, real=BA_N_REAL):
    Ts = BA_N_T if Ts is None else Ts
    basis = C.SEED_MESSEN_BA_N
    m = NM.netz_messung("ba", N, Ts, real, ableiten(basis, 5, N, g), ableiten(basis, 6, N, g))
    return {"k1": m.k1, "k2": m.k2, "t_het": m.t_het, "einsatz": _num(m.einsatz.t), "formel_einsatz": m.formel_einsatz, "kanten": m.kanten,
            "P": _liste(m.P), "S": _liste(m.S)}


def abschnitt_ba_n():
    out = {"real": BA_N_REAL, "Ts": BA_N_T, "basis": hex(C.SEED_MESSEN_BA_N), "reihe": []}
    t0 = time.perf_counter()
    for N, n_graphen in BA_N_GRAPHEN.items():
        graphen = [ba_n_graph(N, g) for g in range(n_graphen)]
        out["reihe"].append({"N": N, "graphen": graphen})
        print(f"  BA N = {N}: {n_graphen} Graphen, bis jetzt {time.perf_counter() - t0:.0f} s", flush=True)
    return out


ABSCHNITTE = {"torus": abschnitt_torus, "netz10k": lambda: abschnitt_netz("10k"), "netz1k": lambda: abschnitt_netz("1k"), "ba_n": abschnitt_ba_n}


def lade():
    if PFAD.exists():
        return json.loads(PFAD.read_text(encoding="utf-8"))
    return {"version": VERSION}


def schreibe(daten):
    daten["version"] = VERSION
    PFAD.parent.mkdir(exist_ok=True)
    PFAD.write_text(json.dumps(daten, separators=(",", ":"), allow_nan=False), encoding="utf-8")


# ---------------------------------------------------------------- Prüfung
def _stichprobe(n: int):
    return sorted({0, n // 2, n - 1})


def pruefe(voll: bool = False, nur_kleine: bool = False):
    """Rechnet eine Stichprobe (oder alles) neu und vergleicht exakt mit der JSON; gibt die Liste der Abweichungen zurück (leer = in Ordnung)."""
    d = lade()
    fehler = []
    for zelle in d.get("torus", []):
        art, L, real = zelle["art"], zelle["L"], zelle["real"]
        if nur_kleine and L > 64:
            continue
        idx = list(range(len(zelle["Ts"]))) if voll else _stichprobe(len(zelle["Ts"]))
        neu = torus_zelle(art, L, real, [zelle["Ts"][i] for i in idx], int(zelle["seed"], 16))
        for key in ("p", "se", "mittel", "zaehler"):
            alt = np.asarray(zelle[key], dtype=float)[idx]
            if not np.array_equal(alt, np.asarray(neu[key], dtype=float)):
                fehler.append(f"Torus {art}er L = {L}: {key} weicht ab")
    for profil in ("10k", "1k"):
        abschn = d.get("netz" + profil)
        if not abschn:
            continue
        if nur_kleine and profil == "10k":
            continue
        for typ, block in abschn["typen"].items():
            gs = range(len(block["graphen"])) if voll else [0]
            for g in gs:
                idx = list(range(len(block["Ts"]))) if voll else _stichprobe(len(block["Ts"]))
                alt = block["graphen"][g]
                neu = netz_graph(profil, typ, g, abschn["N"], [block["Ts"][i] for i in idx], abschn["real"], int(abschn["basis"], 16))
                # exakt: alles, was nur aus ganzen Zahlen und Münzvergleichen folgt; mit Toleranz: alles mit exp, log, Potenzen (libm weicht zwischen Plattformen im letzten Bit ab)
                for key in ("k1", "k2", "t_het", "kanten"):
                    if alt[key] != neu[key]:
                        fehler.append(f"Netz {profil} {typ} Graph {g}: {key} weicht ab ({alt[key]} gegen {neu[key]})")
                for key in ("formel_einsatz", "formel_einsatz25", "gleichung_einsatz", "gleichung_einsatz25"):
                    if not math.isclose(alt[key], neu[key], rel_tol=1e-10):
                        fehler.append(f"Netz {profil} {typ} Graph {g}: {key} weicht ab ({alt[key]} gegen {neu[key]})")
                if not np.array_equal(np.asarray(alt["P"], dtype=float)[idx], np.asarray(neu["P"], dtype=float)):
                    fehler.append(f"Netz {profil} {typ} Graph {g}: P weicht ab")
                if not np.allclose(np.asarray(alt["S"], dtype=float)[idx], np.asarray(neu["S"], dtype=float), rtol=1e-10, atol=1e-12):
                    fehler.append(f"Netz {profil} {typ} Graph {g}: S weicht ab")
                if voll and (alt["einsatz"] != neu["einsatz"] or alt["einsatz25"] != neu["einsatz25"]):
                    fehler.append(f"Netz {profil} {typ} Graph {g}: Einsatz weicht ab")
    ba = d.get("ba_n")
    if ba and not nur_kleine:
        for eintrag in ba["reihe"]:
            if eintrag["N"] > 10000 and not voll:
                continue
            g = 0
            idx = list(range(len(ba["Ts"]))) if voll else _stichprobe(len(ba["Ts"]))
            alt = eintrag["graphen"][g]
            neu = ba_n_graph(eintrag["N"], g, [ba["Ts"][i] for i in idx], ba["real"])
            for key in ("k1", "k2", "t_het", "kanten"):
                if alt[key] != neu[key]:
                    fehler.append(f"BA N = {eintrag['N']}: {key} weicht ab")
            if not math.isclose(alt["formel_einsatz"], neu["formel_einsatz"], rel_tol=1e-10):
                fehler.append(f"BA N = {eintrag['N']}: formel_einsatz weicht ab")
            if not np.array_equal(np.asarray(alt["P"], dtype=float)[idx], np.asarray(neu["P"], dtype=float)):
                fehler.append(f"BA N = {eintrag['N']}: P weicht ab")
    return fehler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--abschnitt", choices=sorted(ABSCHNITTE))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--voll", action="store_true")
    args = ap.parse_args()
    if args.check:
        t0 = time.perf_counter()
        fehler = pruefe(args.voll)
        for f in fehler:
            print("ABWEICHUNG:", f)
        print(f"GESAMT: {'Vollprüfung' if args.voll else 'Stichprobe'}, {len(fehler)} Abweichungen, {time.perf_counter() - t0:.0f} s")
        return 1 if fehler else 0
    if not args.abschnitt:
        ap.error("--abschnitt oder --check angeben")
    daten = lade()
    daten[args.abschnitt] = ABSCHNITTE[args.abschnitt]()
    schreibe(daten)
    print(f"geschrieben: {PFAD} ({PFAD.stat().st_size} Byte)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
