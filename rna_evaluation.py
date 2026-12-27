"""Auswertung: Analysen der fünf Experimente und alle Verdikte als reine Funktionen `verdict_*(...) -> (Art, Text)`.

Die App ruft `getattr(st, Art)(Text)`; tests/test_verdicts.py setzt die Zahlen von Hand und prüft Schwellen und jede Zahl im Text. Zahlen im Text werden mit deutschem
Dezimalkomma gebildet (`fmt`)."""

import math
from dataclasses import dataclass

import numpy as np

import rna_constants as C
import rna_daten as D
import rna_formeln as F
import rna_gitter as G
import rna_netz as Nz
import rna_netzmessung as NM
import rna_perkolation as P
from rna_strom import ableiten


# ---------------------------------------------------------------- Formatierung
def fmt(x, n: int = 3) -> str:
    """Zahl mit Dezimalkomma; nan und None als Gedankenstrich."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{n}f}".replace(".", ",")


def prozent(x, n: int = 1) -> str:
    return fmt(x, n) + " %"


def raster_text(Ts) -> str:
    """Kleinster Abstand der T-Werte (das Raster, auf dem die Kreuzung linear interpoliert wird)."""
    d = np.diff(np.asarray(Ts, dtype=float))
    return fmt(float(d.min()), 4) if d.size else "–"


def t_bereich(lo: float, hi: float):
    """Wirksamer T-Bereich: ist hi nicht größer als lo, gilt hi = lo + 0,05 (dann steht ein Hinweis in der App)."""
    return (lo, hi) if hi > lo else (lo, round(lo + 0.05, 4))


# ================================================================ Experiment 1 und 2: Gitter
@dataclass(frozen=True)
class GitterAnalyse:
    quelle: str                     # "live", "eingefroren", "zu_teuer" (kein Lauf, keine Tabelle), "fehlt" (nicht gemessen)
    L: int
    art: int
    reihe: P.Reihe | None
    kosten_s: float                 # geschätzte lokale Sekunden des Live-Laufs (Planungsgröße), auch bei "zu_teuer"
    hinweis: str = ""

    @property
    def grad(self) -> int:
        return self.art


def gitter_kosten(L: int, art: int, nT: int, real: int) -> float:
    return P.kosten_reihe(G.kantenzahl(L, art), nT, real)


def analysiere_gitter(L: int, art: int, t_lo: float, t_hi: float, real: int, seed: int) -> GitterAnalyse:
    """Eine Reihe für den Torus: live, wenn der Kostenzähler es erlaubt, sonst die eingefrorene Zelle (wenn es sie gibt)."""
    lo, hi = t_bereich(t_lo, t_hi)
    kosten = gitter_kosten(L, art, C.NT_LIVE, real)
    zelle = D.torus_zelle(art, L)
    live_moeglich = L in C.L_LIVE and P.erlaubt(G.kantenzahl(L, art), C.NT_LIVE, real)
    if live_moeglich:
        a, b = G.torus_kanten(L, art)
        Ts = NM.t_gitter(lo, hi)
        return GitterAnalyse("live", L, art, P.messreihe(a, b, L * L, Ts, real, ableiten(seed, 11, art, L)), kosten)
    if zelle is not None:
        hinweis = ""
        if L in C.L_LIVE:
            hinweis = (f"Dieser Lauf würde etwa {fmt(kosten, 1)} s lokal brauchen (Grenze {fmt(C.LIVE_BUDGET_S, 1)} s): weniger Realisierungen oder ein kleineres L "
                       "rechnen live; hier steht die eingefrorene Messung.")
        return GitterAnalyse("eingefroren", L, art, D.reihe_aus_zelle(zelle), kosten, hinweis)
    if L in C.L_LIVE:
        return GitterAnalyse("zu_teuer", L, art, None, kosten,
                             f"Dieser Lauf würde etwa {fmt(kosten, 1)} s lokal brauchen (Grenze {fmt(C.LIVE_BUDGET_S, 1)} s) und es gibt dafür keine eingefrorene Messung: weniger Realisierungen wählen.")
    return GitterAnalyse("fehlt", L, art, None, kosten, f"Für L = {L} mit {art}er-Nachbarschaft gibt es keine eingefrorene Messung.")


def quelle_text(a: GitterAnalyse) -> str:
    r = a.reihe
    if r is None:
        return "keine Messung"
    if a.quelle == "live":
        return f"live, {r.real} Realisierungen je T, {len(r.Ts)} Werte von T, kleinster Abstand {raster_text(r.Ts)}"
    return f"eingefrorene Messung, {r.real} Realisierungen je T, {len(r.Ts)} Werte von T, kleinster Abstand {raster_text(r.Ts)}"


def theta_erlaubt(pct: int, L: int) -> bool:
    """θ N muss mindestens C.THETA_MIN_KNOTEN Knoten sein (sonst ist „Ausbruch“ kein Ausbruch)."""
    return P.knoten_schwelle(pct, L * L) >= C.THETA_MIN_KNOTEN


def verdict_schwelle(L: int, art: int, niveau: float, kreuz: dict, quelle: str):
    """Verdikt 1: die Schwelle als Spanne über die Definitionen von Ausbruch (θ), mit Niveau, L, Nachbarschaft und Quelle."""
    gut = {p: k for p, k in kreuz.items() if k.status == "ok"}
    kopf = f"L = {L}, {art}er-Nachbarschaft, Niveau {fmt(niveau, 2)}"
    if len(gut) < len(kreuz):
        fehlt = ", ".join(f"θ = {p} %" for p in kreuz if p not in gut)
        return "warning", (f"{kopf}: Im gewählten Bereich von T erreicht P(Ausbruch) das Niveau nicht für {fehlt} (oder liegt schon im ersten Punkt darüber): "
                           f"den Bereich von T verschieben. ({quelle})")
    if not gut:
        return "warning", f"{kopf}: Keine erlaubte Definition von „Ausbruch“ (θ N muss mindestens {C.THETA_MIN_KNOTEN} Knoten sein). ({quelle})"
    pmin = min(gut, key=lambda p: gut[p].t)
    pmax = max(gut, key=lambda p: gut[p].t)
    if pmin == pmax:
        return "info", f"{kopf}: Die Schwelle liegt für θ = {pmin} % bei {fmt(gut[pmin].t)}; für eine Spanne braucht es mindestens zwei erlaubte Definitionen. Die Gleichung sagt {fmt(1.0 / art)}. ({quelle})"
    s = gut[pmax].t - gut[pmin].t
    text = (f"{kopf}: Die Schwelle liegt je nach Definition von „Ausbruch“ zwischen {fmt(gut[pmin].t)} (θ = {pmin} %) und {fmt(gut[pmax].t)} (θ = {pmax} %), "
            f"Spannweite {fmt(s)}; die Gleichung sagt {fmt(1.0 / art)}. ({quelle})")
    return ("warning" if s >= 0.03 else "info"), text


def vorzeichenwechsel(Ts, diff):
    """Erstes Intervall (T_vorher, T_nachher), in dem `diff` von positiv auf höchstens null wechselt; None, wenn es keins gibt (nan überspringen)."""
    for j in range(1, len(Ts)):
        if not (math.isnan(diff[j]) or math.isnan(diff[j - 1])) and diff[j - 1] > 0 >= diff[j]:
            return float(Ts[j - 1]), float(Ts[j])
    return None


def endgroesse_zeile(r: P.Reihe, art: int, T_wunsch: float, pct: int):
    """Werte am nächsten gemessenen T: (T, Gleichung, unbedingt, bedingt oder nan)."""
    j = int(np.argmin(np.abs(np.asarray(r.Ts) - T_wunsch)))
    return r.Ts[j], F.gleichung(art * r.Ts[j]), float(r.mittel[j]), float(r.bedingt(pct)[j])


def _richtung(g: float, x: float, tol: float = 5e-4) -> str:
    if math.isnan(x):
        return "nicht definiert"
    if abs(g - x) <= tol:
        return "gleich"
    return "über" if g > x else "unter"


def verdict_endgroesse(T: float, gleichung: float, unbedingt: float, bedingt: float, pct: int, art: int, L: int, wechsel_bedingt, wechsel_unbedingt):
    """Verdikt 2: Gleichung gegen die unbedingte und die bedingte mittlere Endgröße des Gitters; beide Vorzeichen werden genannt, „kein Ausbruch“ ist keine Endgröße 0."""
    bed = f"bedingt (nur Cluster ab θ = {pct} %) {fmt(bedingt)}" if not math.isnan(bedingt) else f"bedingt nicht definiert (kein Ausbruch ab θ = {pct} % in den Realisierungen)"
    text = (f"L = {L}, {art}er, T = {fmt(T, 3)}: Gleichung {fmt(gleichung)}, Gitter unbedingt {fmt(unbedingt)}, {bed}. "
            f"Die Gleichung liegt gegen bedingt {_richtung(gleichung, bedingt)}, gegen unbedingt {_richtung(gleichung, unbedingt)}.")

    def wechsel(w):
        return f"zwischen T = {fmt(w[0], 3)} und {fmt(w[1], 3)}" if w else "im gemessenen Bereich nicht"

    text += f" Vorzeichenwechsel gegen bedingt {wechsel(wechsel_bedingt)}, gegen unbedingt {wechsel(wechsel_unbedingt)}."
    return "info", text


# ================================================================ Experiment 3: Netz
@dataclass(frozen=True)
class NetzAnalyse:
    quelle: str                     # "live", "eingefroren" oder "zu_teuer"
    typ: str
    N: int
    live: NM.NetzMessung | None
    graphen: tuple                  # bei "eingefroren": die Graphen-Einträge der Tabelle
    Ts: tuple
    kosten_s: float
    hinweis: str = ""


def netz_kosten(typ: str, N: int, nT: int, real: int) -> float:
    return P.kosten_reihe(max(1, N * C.MITTELGRAD // 2), nT, real, typ)


def analysiere_netz(typ: str, N: int, t_lo: float, t_hi: float, real: int, seed: int) -> NetzAnalyse:
    lo, hi = t_bereich(t_lo, t_hi)
    kosten = netz_kosten(typ, N, C.NT_LIVE, real)
    if N in C.NETZ_N_LIVE and kosten <= C.LIVE_BUDGET_S:
        Ts = NM.t_gitter(lo, hi)
        m = NM.netz_messung(typ, N, Ts, real, ableiten(seed, 21, TYP_NR[typ], N), ableiten(seed, 22, TYP_NR[typ], N))
        return NetzAnalyse("live", typ, N, m, (), Ts, kosten)
    block = D.netz_block("10k", typ) if N == 10000 else (D.netz_block("1k", typ) if N == 1000 else None)
    if block is not None:
        hinweis = ""
        if N in C.NETZ_N_LIVE:
            hinweis = (f"Dieser Lauf würde etwa {fmt(kosten, 1)} s lokal brauchen (Grenze {fmt(C.LIVE_BUDGET_S, 1)} s): weniger Realisierungen rechnen live; "
                       "hier steht die eingefrorene Messung.")
        return NetzAnalyse("eingefroren", typ, N, None, tuple(block["graphen"]), tuple(block["Ts"]), kosten, hinweis)
    return NetzAnalyse("zu_teuer", typ, N, None, (), (), kosten,
                       f"Dieser Lauf würde etwa {fmt(kosten, 1)} s lokal brauchen (Grenze {fmt(C.LIVE_BUDGET_S, 1)} s) und es gibt dafür keine eingefrorene Messung: weniger Realisierungen wählen.")


TYP_NR = {"reg": 1, "gnp": 2, "ba": 3}


def referenz_n1000_text() -> str:
    """Satz aus der eingefrorenen Messung N = 1000 (20 Graphen je Typ): Einsatz minus Formel, relativ zur Formel, je Typ; leer, wenn die Tabelle fehlt."""
    teile = []
    for typ, name in (("reg", "regulär"), ("gnp", "G(n,p)"), ("ba", "Barabási-Albert")):
        blk = D.netz_block("1k", typ)
        if blk is None:
            return ""
        e, f = D.grad(blk, "einsatz"), D.grad(blk, "formel_einsatz")
        n = len(blk["graphen"])
        rel = float(np.mean([(g["einsatz"] - g["formel_einsatz"]) / g["formel_einsatz"] * 100 for g in blk["graphen"] if g["einsatz"] is not None]))
        teile.append(f"{name} {fmt(rel, 1)} %")
    return ("Eingefrorene Messung bei N = 1000 (20 Graphen je Typ), Einsatz minus Formel in Prozent der Formel: " + ", ".join(teile) + ".")


def verdict_netz(typ: str, N: int, einsatz: float, formel: float, gleichung: float, k2: float, real: int, quelle: str, ref_text: str = ""):
    """Verdikt 3 (ein Graph, live): nennt die Zahlen des laufenden Graphen und sagt nie „die Formel trifft“; `einsatz` darf nan sein (Niveau im Bereich nicht gekreuzt)."""
    name = NM_NAMEN[typ]
    if math.isnan(einsatz):
        return "warning", (f"{name}, N = {N}: Im gewählten Bereich von T wird das Niveau 0,05 nicht von unten gekreuzt (oder liegt schon im ersten Punkt darüber); "
                           f"Formel {fmt(formel, 4)}, Gleichung {fmt(gleichung, 4)}: den Bereich verschieben. ({quelle})")
    d = einsatz - formel
    text = (f"{name}, N = {N} (dieser eine Graph, ⟨k²⟩ = {fmt(k2, 1)}): Einsatz {fmt(einsatz, 4)}, Formel {fmt(formel, 4)}, Gleichung {fmt(gleichung, 4)}; "
            f"Einsatz minus Formel {fmt(d, 4)} ({fmt(d / formel * 100, 1)} % der Formel), Einsatz minus Gleichung {fmt(einsatz - gleichung, 4)}. ({quelle})")
    if ref_text and N <= 2000:
        text += " " + ref_text
    return "info", text


NM_NAMEN = Nz.NETZ_NAMEN


def verdict_netz_gemittelt(typ: str, N: int, einsatz_mittel: float, formel_mittel: float, gleichung: float, n_graphen: int, negativ: int, real: int):
    """Verdikt 3 für die eingefrorene Messung: Mittel über Graphen, mit Zählung des Vorzeichens von Einsatz minus Formel."""
    d = einsatz_mittel - formel_mittel
    return "info", (f"{NM_NAMEN[typ]}, N = {N}, Mittel über {n_graphen} Graphen ({real} Realisierungen je Graph und T): Einsatz {fmt(einsatz_mittel, 4)}, Formel {fmt(formel_mittel, 4)}, "
                    f"Gleichung {fmt(gleichung, 4)}; Einsatz minus Formel {fmt(d, 4)} ({fmt(d / formel_mittel * 100, 1)} % der Formel), negativ in {negativ} von {n_graphen} Graphen.")


# ================================================================ Experiment 4: Gradverteilung
def formelreihe(k1: float, k2: float):
    """Die drei Schwellen für denselben Graphen: homogenes Mittelfeld 1/⟨k⟩, Baum ⟨k⟩/(⟨k²⟩ − ⟨k⟩), SIS ⟨k⟩/⟨k²⟩ (andere Aufgabe, nur zur Abgrenzung)."""
    return {"mittelfeld": F.schwelle_mittelfeld(k1), "baum": F.schwelle_baum(k1, k2), "sis": F.schwelle_sis(k1, k2)}


def verdict_gradverteilung(k1: float, k2: float, formel_einsatz: float, gemessen: float, gleichung_einsatz: float, vergleich: dict):
    """Verdikt 4: ⟨k²⟩ gegen ⟨k⟩² + ⟨k⟩ (Poisson) und beide Richtungen aus den drei Verteilungen der eingefrorenen Messung (keine Regel).

    `vergleich`: {Typname: (⟨k²⟩, gemessener Einsatz) oder (⟨k²⟩, Einsatz, Standardfehler des Mittels über die Graphen)}; leer, wenn die Tabelle fehlt.
    Mit Standardfehler gilt ein Abstand bis zu zwei Standardfehlern als „gleich innerhalb der Messung“, nicht als später oder früher."""
    poisson = k1 * k1 + k1
    text = (f"⟨k⟩ = {fmt(k1, 1)}, ⟨k²⟩ = {fmt(k2, 1)} (Poisson: {fmt(poisson, 0)}): Einsatz der Formel {fmt(formel_einsatz, 4)}, gemessen {fmt(gemessen, 4)}, "
            f"Gleichung {fmt(gleichung_einsatz, 4)}.")
    if vergleich:
        teile = []
        for name, werte in vergleich.items():
            k2v, e = werte[0], werte[1]
            se = werte[2] if len(werte) > 2 else None
            if se is not None and abs(e - gleichung_einsatz) <= 2.0 * se:
                lage = "gleich der Gleichung innerhalb der Messung (zwei Standardfehler)"
            else:
                lage = ("später" if e > gleichung_einsatz else "früher") + " als die Gleichung"
            teile.append(f"{name}: ⟨k²⟩ {fmt(k2v, 1)}, Einsatz {fmt(e, 4)} ({lage})")
        text += " Drei Verteilungen bei N = 10 000, keine Regel – " + "; ".join(teile) + "."
    return "info", text


def vergleich_verteilungen():
    """{Typname: (⟨k²⟩ Mittel, Einsatz Mittel, Standardfehler des Einsatzes)} aus der eingefrorenen Messung N = 10^4; leer, wenn die Tabelle fehlt."""
    out = {}
    for typ, name in (("reg", "regulär"), ("gnp", "G(n,p)"), ("ba", "Barabási-Albert")):
        blk = D.netz_block("10k", typ)
        if blk is None:
            return {}
        ein = D.grad(blk, "einsatz")
        se = float(ein.std(ddof=1) / len(ein) ** 0.5) if len(ein) > 1 else None
        out[name] = (float(D.grad(blk, "k2").mean()), float(ein.mean()), se)
    return out


# ================================================================ Experiment 5: Gegenfall
def gegenfall(c: int, beta: float, gamma: float):
    """Alle Größen des Gegenfalls: T aus β und γ; Formel für Poisson, regulär, Zwei-Grade-Netz; Gleichung; Verwechslung R0 = β⟨k⟩."""
    T = F.T_aus_beta_gamma(beta, gamma)
    pk_p, pk_r, pk_z = F.gradverteilung_poisson(float(c)), F.gradverteilung_regulaer(c), F.gradverteilung_zwei_grade(c)
    return {
        "T": T,
        "gleichung": F.gleichung(c * T),
        "verwechslung": F.gleichung(F.verwechslung_R0(c, beta)),
        "poisson": F.formel_S(pk_p, T),
        "regulaer": F.formel_S(pk_r, T),
        "zwei": F.formel_S(pk_z, T),
        "k2_poisson": F.momente(pk_p)[1],
        "k2_regulaer": F.momente(pk_r)[1],
        "k2_zwei": F.momente(pk_z)[1],
    }


def verdict_gegenfall(c: int, T: float, formel_gnp: float, gleichung: float, formel_reg: float):
    """Verdikt 5: G(n,p): Formel gleich Gleichung (Formel gegen Formel, keine Messung); regulär: Abstand mit Vorzeichen."""
    d = formel_gnp - gleichung
    d_text = "kein Unterschied (unter 0,000000001; Formel gegen Formel, keine Messung)" if abs(d) < 1e-9 else fmt(d, 6)
    d2 = formel_reg - gleichung
    return "success", (f"G(n,p), c = {c}, T = {fmt(T, 3)}: Formel {fmt(formel_gnp, 4)}, Gleichung {fmt(gleichung, 4)}, Unterschied {d_text}; "
                       f"regulär mit Grad {c}: Formel {fmt(formel_reg, 4)}, Unterschied zur Gleichung {fmt(d2, 3)}.")


def zeile_verwechslung(c: int, beta: float, gamma: float, T: float, richtig: float, falsch: float, formel: float) -> str:
    return (f"T = β/(β+γ) = {fmt(T, 3)} (β = {fmt(beta, 2)}, γ = {fmt(gamma, 2)}): Gleichung mit R0 = ⟨k⟩T = {fmt(c * T, 3)} gibt {fmt(richtig, 3)}, "
            f"mit R0 = β⟨k⟩ = {fmt(c * beta, 3)} (Verwechslung) {fmt(falsch, 3)}, Formel für G(n,p) {fmt(formel, 3)}.")


def max_abstand_poisson(c: int, Ts=None) -> float:
    """Größter Abstand zwischen Formel (Poisson) und Gleichung über ein T-Raster 0,01 bis 0,99: Formel gegen Formel, bis auf Rechenfehler null."""
    Ts = np.round(np.arange(0.01, 0.995, 0.01), 4) if Ts is None else Ts
    pk = F.gradverteilung_poisson(float(c))
    return float(max(abs(F.formel_S(pk, T) - F.gleichung(c * T)) for T in Ts))


# ================================================================ Auswertung der eingefrorenen Messungen
def tabelle_schwellen(art: int, niveau: float) -> dict:
    """{L: {θ: Kreuzung}} aus den eingefrorenen Zellen der Nachbarschaft `art` beim gegebenen Niveau (nur Größen, die die Tabelle enthält)."""
    out = {}
    for L in C.L_FROZEN_JE_ART[art]:
        z = D.torus_zelle(art, L)
        if z is not None:
            out[L] = P.schwellen(D.reihe_aus_zelle(z), niveau)
    return out


def spannweiten(art: int, niveau: float) -> dict:
    """{L: Spannweite der Schwelle über die vier Definitionen} (nan, wenn eine Definition das Niveau im gemessenen T-Bereich nicht kreuzt)."""
    return {L: P.spannweite(k) for L, k in tabelle_schwellen(art, niveau).items()}


def netz_gemittelt(a: NetzAnalyse) -> dict:
    """Kurven und Kennzahlen der eingefrorenen Netze eines Typs: Mittel über die Graphen (gleiches T-Gitter)."""
    gs = a.graphen
    Pm = np.mean([g["P"] for g in gs], axis=0)
    Sm = np.mean([g["S"] for g in gs], axis=0)
    k1 = float(np.mean([g["k1"] for g in gs]))
    einsatz = np.array([g["einsatz"] for g in gs if g["einsatz"] is not None], dtype=float)
    formel = np.array([g["formel_einsatz"] for g in gs if g["einsatz"] is not None], dtype=float)
    return {
        "Ts": a.Ts, "P": Pm, "S": Sm, "G": np.array([F.gleichung(k1 * T) for T in a.Ts]), "k1": k1, "k2": float(np.mean([g["k2"] for g in gs])),
        "einsatz": float(einsatz.mean()), "formel": float(formel.mean()), "gleichung": F.gleichung_T_bei_niveau(k1, 0.05),
        "n": len(gs), "negativ": int((einsatz < formel).sum()), "positiv": int((einsatz > formel).sum()),
    }


def netz_tabellenzeilen(profil: str):
    """Zeilen der Tabelle „Einsatz je Netztyp“: je Typ Mittel über die Graphen (Niveau 0,05 und 0,25), mit Zählung des Vorzeichens von Einsatz minus Formel."""
    zeilen = []
    for typ in C.COLORS_TYP:
        blk = D.netz_block(profil, typ)
        if blk is None:
            continue
        gs = [g for g in blk["graphen"] if g["einsatz"] is not None and g["einsatz25"] is not None]
        e05 = np.array([g["einsatz"] for g in gs])
        f05 = np.array([g["formel_einsatz"] for g in gs])
        e25 = np.array([g["einsatz25"] for g in gs])
        f25 = np.array([g["formel_einsatz25"] for g in gs])
        zeilen.append({
            "typ": typ, "graphen": len(gs), "k2": float(np.mean([g["k2"] for g in gs])), "t_het": float(np.mean([g["t_het"] for g in gs])),
            "einsatz": float(e05.mean()), "formel": float(f05.mean()), "gleichung": float(np.mean([g["gleichung_einsatz"] for g in gs])),
            "diff": float((e05 - f05).mean()), "rel": float(((e05 - f05) / f05).mean() * 100), "negativ": int((e05 < f05).sum()), "positiv": int((e05 > f05).sum()),
            "einsatz25": float(e25.mean()), "formel25": float(f25.mean()), "diff25": float((e25 - f25).mean()),
        })
    return zeilen


def pearson_ba_k2_einsatz() -> float:
    """Pearson-Korrelation zwischen ⟨k²⟩ und Einsatz über die 20 BA-Graphen (N = 10^4); ⟨k⟩ ist bei BA nahezu konstant (2m(N − m)/N). nan, wenn die Tabelle fehlt."""
    blk = D.netz_block("10k", "ba")
    if blk is None:
        return math.nan
    gs = [g for g in blk["graphen"] if g["einsatz"] is not None]
    k2 = np.array([g["k2"] for g in gs])
    e = np.array([g["einsatz"] for g in gs])
    return float(np.corrcoef(k2, e)[0, 1])


def ba_n_reihe():
    """[(N, ⟨k²⟩ Mittel, T_het Mittel, Einsatz Mittel, Zahl der Graphen)] der eingefrorenen BA-Reihe über N."""
    d = D.ba_n()
    if not d:
        return []
    out = []
    for e in d["reihe"]:
        gs = e["graphen"]
        eins = [g["einsatz"] for g in gs if g["einsatz"] is not None]
        out.append((e["N"], float(np.mean([g["k2"] for g in gs])), float(np.mean([g["t_het"] for g in gs])), float(np.mean(eins)) if eins else math.nan, len(gs)))
    return out


def simulation_fuer_gegenfall():
    """Eingefrorene Simulation N = 10^4 (nur ⟨k⟩ = 8) für regulär und G(n,p): {Typ: (T, Mittel von P über die Graphen)}; leer, wenn die Tabelle fehlt."""
    out = {}
    for typ in ("reg", "gnp"):
        blk = D.netz_block("10k", typ)
        if blk is not None:
            out[typ] = (list(blk["Ts"]), np.mean([g["P"] for g in blk["graphen"]], axis=0).tolist())
    return out
