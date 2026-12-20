"""Misst die lokale Rechenzeit der Live-Läufe mit dem Kern der App und vergleicht sie mit dem Kostenzähler (rna_constants.KOSTEN_*).

Aufruf (ein Prozess, ein Kern):  OMP_NUM_THREADS=1 python -X utf8 -B tools/rna_kosten.py
Schreibt den Messbericht auf die Standardausgabe; die Zahlen gehören in die README (Abschnitt Rechenzeit) und BAU-03.md. Kein Test hängt von diesen Zeiten ab."""

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rna_constants as C            # noqa: E402
import rna_gitter as G               # noqa: E402
import rna_netz as Nz                # noqa: E402
import rna_netzmessung as NM         # noqa: E402
import rna_perkolation as P          # noqa: E402

WIEDERHOLUNGEN = 5


def median_s(f):
    zeiten = []
    for _ in range(WIEDERHOLUNGEN):
        t0 = time.perf_counter()
        f()
        zeiten.append(time.perf_counter() - t0)
    return min(zeiten), statistics.median(zeiten), max(zeiten)


def main():
    print(f"# Live-Kosten, {WIEDERHOLUNGEN} Wiederholungen (Minimum / Median / Maximum in Sekunden), 16 Werte von T, ein Kern")
    for art, L, real in ((4, 32, 100), (4, 48, 100), (4, 48, 50), (4, 64, 50), (4, 64, 100), (8, 32, 50), (8, 48, 50), (8, 64, 50)):
        a, b = G.torus_kanten(L, art)
        Ts = NM.t_gitter(0.1, 0.6)
        lo, med, hi = median_s(lambda: P.messreihe(a, b, L * L, Ts, real, 1))
        modell = P.kosten_reihe(len(a), C.NT_LIVE, real)
        print(f"Torus {art}er L={L:3d}, 16 T x {real:3d}: {lo:5.2f} / {med:5.2f} / {hi:5.2f} s, Zähler {modell:5.2f} s, erlaubt: {P.erlaubt(len(a), C.NT_LIVE, real)}")
    for typ in ("reg", "gnp", "ba"):
        for N, real in ((500, 50), (1000, 50), (2000, 50), (2000, 30)):
            Ts = NM.t_gitter(0.05, 0.3)
            lo, med, hi = median_s(lambda: NM.netz_messung(typ, N, Ts, real, 3, 4))
            modell = P.kosten_reihe(N * C.MITTELGRAD // 2, C.NT_LIVE, real, typ)
            print(f"Netz {typ} N={N:5d}, 16 T x {real:3d}: {lo:5.2f} / {med:5.2f} / {hi:5.2f} s, Zähler {modell:5.2f} s, erlaubt: {modell <= C.LIVE_BUDGET_S}")
    print("# Graph erzeugen allein (Sekunden, Median)")
    for typ in ("reg", "gnp", "ba"):
        for N in (1000, 2000):
            lo, med, hi = median_s(lambda: Nz.erzeuge(typ, N, 5))
            print(f"{typ} N={N}: {med:5.3f} s ({med * 1e6 / (N * C.MITTELGRAD // 2):.1f} µs je Kante)")


if __name__ == "__main__":
    main()
