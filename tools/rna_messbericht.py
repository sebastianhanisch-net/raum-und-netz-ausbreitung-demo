"""Druckt alle Zahlen der README aus den eingefrorenen Messungen (data/rna_tables.json) und ein paar Live-Läufen mit dem Kern der App.

Aufruf:  python -X utf8 -B tools/rna_messbericht.py            (nur Tabellen, Sekunden)
         python -X utf8 -B tools/rna_messbericht.py --live     (dazu die Live-Läufe der Presets, einige Sekunden)
Die README zitiert diese Ausgabe; tests/test_claims.py rechnet jede dort genannte Zahl nach."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rna_constants as C            # noqa: E402
import rna_daten as D                # noqa: E402
import rna_evaluation as ev          # noqa: E402
import rna_formeln as F              # noqa: E402
import rna_perkolation as P          # noqa: E402

f = ev.fmt


def torus():
    for art in (4, 8):
        for niveau in (0.5, 0.05):
            print(f"\n## Torus {art}er, Niveau {niveau}: Schwelle je θ (1 / 5 / 20 / 50 %), Spannweite, Gleichung {f(1 / art, 4)}")
            for L, kz in ev.tabelle_schwellen(art, niveau).items():
                z = D.torus_zelle(art, L)
                print(f"  L = {L:3d} ({z['real']} Realisierungen, {len(z['Ts'])} Werte von T): " + "  ".join(f"{p} %: {f(kz[p].t, 4)} (±{f(kz[p].se, 4)})" for p in C.PCTS) + f"  Spannweite {f(P.spannweite(kz), 4)}")
    print("\n## Endgröße am Wechsel: Gleichung gegen Gitter (4er, Vorzeichenwechsel)")
    for art, L in ((4, 64), (4, 128), (4, 256), (8, 64)):
        z = D.torus_zelle(art, L)
        r = D.reihe_aus_zelle(z)
        gl = [F.gleichung(art * t) for t in r.Ts]
        for pct in (5,):
            bed = r.bedingt(pct)
            d_b = [g - b if not math.isnan(b) else math.nan for g, b in zip(gl, bed)]
            d_u = [g - u for g, u in zip(gl, r.mittel)]
            print(f"  {art}er L = {L}, θ = {pct} %: Wechsel gegen bedingt {ev.vorzeichenwechsel(r.Ts, d_b)}, gegen unbedingt {ev.vorzeichenwechsel(r.Ts, d_u)}")
    print("\n## L = 256, 4er: P(Ausbruch) bei T = 0,30 (kein Ausbruch erwartet) und Endgröße bei T = 0,52")
    z = D.torus_zelle(4, 256)
    r = D.reihe_aus_zelle(z)
    for T in (0.30, 0.45, 0.50, 0.52, 0.60):
        j = int(np.argmin(np.abs(np.asarray(r.Ts) - T)))
        print(f"  T = {r.Ts[j]:.4f}: P_5 % {f(r.p[j, 1], 4)}, unbedingt {f(r.mittel[j], 4)}, bedingt {f(r.bedingt(5)[j], 4)}, Gleichung {f(F.gleichung(4 * r.Ts[j]), 4)}")


def netze():
    for profil in ("10k", "1k"):
        print(f"\n## Netze N = {10000 if profil == '10k' else 1000}")
        for z in ev.netz_tabellenzeilen(profil):
            print(f"  {ev.NM_NAMEN[z['typ']]}: {z['graphen']} Graphen, ⟨k²⟩ {f(z['k2'], 1)}, T_het {f(z['t_het'], 4)}, Einsatz {f(z['einsatz'], 4)}, Formel {f(z['formel'], 4)}, Gleichung {f(z['gleichung'], 4)}, "
                  f"Einsatz − Formel {f(z['diff'], 4)} ({f(z['rel'], 1)} %), negativ/positiv {z['negativ']}/{z['positiv']}, Niveau 0,25: Einsatz {f(z['einsatz25'], 4)}, Formel {f(z['formel25'], 4)}, Differenz {f(z['diff25'], 4)}")
    print("\n## BA über N (Mittel über die Graphen)")
    for n, k2, th, e, g in ev.ba_n_reihe():
        print(f"  N = {n}: {g} Graphen, ⟨k²⟩ {f(k2, 1)}, T_het {f(th, 4)}, Einsatz {f(e, 4)}")
    print(f"\n## Pearson r(⟨k²⟩, Einsatz) über die BA-Graphen bei N = 10 000: {f(ev.pearson_ba_k2_einsatz(), 3)}")
    blk = D.netz_block("10k", "ba")
    print("  Streuung des Einsatzes zwischen den BA-Graphen (Std, ddof = 1):", f(float(np.std(D.grad(blk, 'einsatz'), ddof=1)), 5), "; ⟨k⟩:", f(float(D.grad(blk, 'k1').mean()), 4))
    print("\n## Gegenfall c = 8, β = 0,2, γ = 1")
    g = ev.gegenfall(8, 0.2, 1.0)
    print("  ", {k: f(v, 4) for k, v in g.items()})
    print("  größter Abstand Formel (Poisson) gegen Gleichung über T = 0,01 … 0,99:", f(ev.max_abstand_poisson(8), 12))
    ts = [round(0.02 * i, 2) for i in range(4, 40)]
    pk = F.gradverteilung_zwei_grade(8)
    print("  Zwei-Grade-Netz: größter Abstand Formel − Gleichung (Betrag) über T:", f(max(abs(F.formel_S(pk, t) - F.gleichung(8 * t)) for t in ts), 4))
    print("  Schwelle Zwei-Grade-Netz:", f(F.schwelle_baum(*F.momente(pk)), 4), "; ⟨k²⟩:", f(F.momente(pk)[1], 1))


def live():
    print("\n## Live-Läufe der Presets (Kern der App, Zufalls-Seed der Voreinstellung)")
    for name, p in C.PRESETS.items():
        if name.startswith("Gitter"):
            a = ev.analysiere_gitter(p["l"], p["nb"], p["tlo"], p["thi"], p["gr"], p["seed"])
            kz = {k: v for k, v in P.schwellen(a.reihe, p["nv"]).items() if ev.theta_erlaubt(k, p["l"])}
            print(f"  {name}: {a.quelle}; " + "  ".join(f"{k} %: {f(v.t, 4)}" for k, v in kz.items()) + f"; Spannweite {f(P.spannweite(kz), 4)}")
        else:
            a = ev.analysiere_netz(p["nt"], p["nn"], p["ntlo"], p["nthi"], p["nr"], p["seed"])
            m = a.live
            print(f"  {name}: {a.quelle}; ⟨k²⟩ {f(m.k2, 1)}, Einsatz {f(m.einsatz.t, 4)} (±{f(m.einsatz.se, 4)}), Formel {f(m.formel_einsatz, 4)}, Gleichung {f(m.gleichung_einsatz, 4)}")


if __name__ == "__main__":
    torus()
    netze()
    if "--live" in sys.argv:
        live()
