"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben; Achsenbereiche sind fest."""

import math

import numpy as np
import plotly.graph_objects as go

import rna_constants as C
import rna_formeln as F


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _vline(fig, x, text, farbe, dash="dot", ypos=1.0):
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, line=dict(color=farbe, width=1.5, dash=dash))
    fig.add_annotation(x=x, y=ypos, text=text, showarrow=False, yanchor="bottom", font=dict(size=11, color=farbe), bgcolor="rgba(255,255,255,0.8)")


def _hline(fig, y, farbe="rgba(120,120,120,0.8)"):
    fig.add_shape(type="line", xref="paper", x0=0, x1=1, y0=y, y1=y, line=dict(color=farbe, width=1, dash="dash"))


def build_kippkurve(r, art: int, niveau: float, pct_aktiv: int):
    """P(Ausbruch ab θ % von N) gegen T für die vier Definitionen; die gewählte kräftig, dazu das Niveau, 1/⟨k⟩ (Gleichung) und 1/(⟨k⟩ − 1) (Baum)."""
    fig = go.Figure()
    for j, pct in enumerate(r.pcts):
        fig.add_trace(go.Scatter(x=list(r.Ts), y=r.p[:, j].tolist(), mode="lines+markers", name=f"θ = {pct} %",
                                 line=dict(color=C.COLORS_THETA[pct], width=4 if pct == pct_aktiv else 1.5), marker=dict(size=5 if pct == pct_aktiv else 3),
                                 hovertemplate=f"θ = {pct} %: T = %{{x:.4f}}, P = %{{y:.3f}}<extra></extra>"))
    lo, hi = float(min(r.Ts)), float(max(r.Ts))
    _hline(fig, niveau)
    for x, text, farbe in ((1.0 / art, f"Gleichung 1/{art}", C.COLOR_GLEICHUNG), (1.0 / (art - 1), f"Baum 1/{art - 1}", C.COLOR_FORMEL)):
        if lo <= x <= hi:
            _vline(fig, x, text, farbe)
    fig.update_xaxes(title_text="Weitergabewahrscheinlichkeit T", range=[lo, hi])
    fig.update_yaxes(title_text="P(Ausbruch)", range=[0, 1.05])
    return _base(fig)


def build_endgroesse(r, art: int, pct: int, T_marke: float | None = None):
    """Mittlere Endgröße (Anteil von N): unbedingt und bedingt gegen die Gleichung (R0 = ⟨k⟩ T)."""
    Ts = list(r.Ts)
    g = [F.gleichung(art * t) for t in Ts]
    bed = r.bedingt(pct)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=Ts, y=g, mode="lines", name="Gleichung (R0 = ⟨k⟩T)", line=dict(color=C.COLOR_GLEICHUNG, width=3)))
    fig.add_trace(go.Scatter(x=Ts, y=r.mittel.tolist(), mode="lines+markers", name="Gitter, unbedingt", line=dict(color=C.COLOR_MESSUNG, width=3), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=Ts, y=[None if math.isnan(x) else float(x) for x in bed], mode="lines+markers", name=f"Gitter, bedingt (ab θ = {pct} %)",
                             line=dict(color=C.COLOR_BEDINGT, width=3, dash="dash"), marker=dict(size=4), connectgaps=False))
    if T_marke is not None and min(Ts) <= T_marke <= max(Ts):
        _vline(fig, T_marke, f"T = {T_marke:.3f}".replace(".", ","), "rgba(80,80,80,0.9)", "dot")
    fig.update_xaxes(title_text="Weitergabewahrscheinlichkeit T", range=[min(Ts), max(Ts)])
    fig.update_yaxes(title_text="mittlere Endgröße (Anteil von N)", range=[0, 1.05])
    return _base(fig)


def build_spannweite(tabelle: dict, art: int, niveau: float):
    """Schwelle gegen L für jede Definition (eingefrorene Messung): `tabelle` = {L: {θ: Kreuzung}}; waagerecht die Gleichung 1/⟨k⟩."""
    fig = go.Figure()
    Ls = sorted(tabelle)
    for pct in C.PCTS:
        ys = [tabelle[L][pct].t if tabelle[L][pct].status == "ok" else None for L in Ls]
        fig.add_trace(go.Scatter(x=[str(L) for L in Ls], y=ys, mode="lines+markers", name=f"θ = {pct} %", line=dict(color=C.COLORS_THETA[pct], width=3),
                                 hovertemplate=f"θ = {pct} %, L = %{{x}}: T = %{{y:.4f}}<extra></extra>"))
    _hline(fig, 1.0 / art, C.COLOR_GLEICHUNG)
    fig.add_annotation(xref="paper", x=0.0, y=1.0 / art, text=f"Gleichung 1/{art}", showarrow=False, yanchor="bottom", xanchor="left", font=dict(color=C.COLOR_GLEICHUNG, size=11))
    fig.update_xaxes(title_text="Kantenlänge L (Torus L × L)", type="category")
    fig.update_yaxes(title_text=f"T beim Niveau {niveau:.2f}".replace(".", ","), range=[0, 0.6 if art == 4 else 0.35])
    return _base(fig)


def build_netz(Ts, P, S, G, einsatz=None, niveaus=(0.05, 0.25), P_name="gemessen", se=None):
    """P(Ausbruch ≥ 5 %) gegen T für ein Netz, dazu die Perkolationsformel S(T) mit der Gradverteilung des Graphen und die Gleichung."""
    Ts = list(Ts)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=Ts, y=list(G), mode="lines", name="Gleichung (R0 = ⟨k⟩T)", line=dict(color=C.COLOR_GLEICHUNG, width=3)))
    fig.add_trace(go.Scatter(x=Ts, y=list(S), mode="lines", name="Perkolationsformel (Gradverteilung des Graphen)", line=dict(color=C.COLOR_FORMEL, width=3, dash="dash")))
    fig.add_trace(go.Scatter(x=Ts, y=list(P), mode="lines+markers", name=P_name, line=dict(color=C.COLOR_MESSUNG, width=3), marker=dict(size=5)))
    for nv in niveaus:
        _hline(fig, nv)
    if einsatz is not None and not math.isnan(einsatz):
        _vline(fig, einsatz, f"Einsatz {einsatz:.4f}".replace(".", ","), C.COLOR_MESSUNG, "dot")
    fig.update_xaxes(title_text="Weitergabewahrscheinlichkeit T", range=[min(Ts), max(Ts)])
    fig.update_yaxes(title_text="P(Ausbruch ≥ 5 % von N), bzw. Formelwert", range=[0, 1.05])
    return _base(fig)


def build_formelreihe(werte: dict, gemessen: float | None, gleichung: float):
    """Die drei Schwellen eines Graphen als Balken (1/⟨k⟩, ⟨k⟩/(⟨k²⟩−⟨k⟩), ⟨k⟩/⟨k²⟩) plus der gemessene Einsatz."""
    namen = ["1/⟨k⟩ (Gleichung)", "⟨k⟩/(⟨k²⟩ − ⟨k⟩) (Baum)", "⟨k⟩/⟨k²⟩ (SIS, andere Aufgabe)"]
    ys = [werte["mittelfeld"], werte["baum"], werte["sis"]]
    fig = go.Figure(go.Bar(x=namen, y=ys, marker_color=[C.COLOR_GLEICHUNG, C.COLOR_FORMEL, C.COLOR_GRAU], hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
    if gemessen is not None and not math.isnan(gemessen):
        fig.add_trace(go.Bar(x=["gemessener Einsatz (Niveau 0,05)"], y=[gemessen], marker_color=C.COLOR_MESSUNG, hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
    fig.update_yaxes(title_text="T", range=[0, max(0.2, max(ys + [gemessen if gemessen and not math.isnan(gemessen) else 0]) * 1.15)])
    fig.update_layout(showlegend=False)
    return _base(fig)


def build_ba_n(reihe):
    """BA über N (eingefrorene Messung): ⟨k²⟩ (links) und T_het gegen Einsatz (rechts); `reihe` = [(N, ⟨k²⟩, T_het, Einsatz)]."""
    Ns = [str(r[0]) for r in reihe]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=Ns, y=[r[2] for r in reihe], mode="lines+markers", name="T_het (Schwelle der Formel)", line=dict(color=C.COLOR_FORMEL, width=3)))
    fig.add_trace(go.Scatter(x=Ns, y=[r[3] for r in reihe], mode="lines+markers", name="gemessener Einsatz", line=dict(color=C.COLOR_MESSUNG, width=3)))
    fig.add_trace(go.Scatter(x=Ns, y=[r[1] / 1000.0 for r in reihe], mode="lines+markers", name="⟨k²⟩ / 1000", line=dict(color=C.COLOR_GRAU, width=2, dash="dot")))
    fig.update_xaxes(title_text="Knotenzahl N (BA, m = 4)", type="category")
    fig.update_yaxes(title_text="T, bzw. ⟨k²⟩ / 1000", range=[0, 0.3])
    return _base(fig)


def build_gegenfall(Ts, kurven: dict, T_marke: float, simulation: dict | None = None):
    """Endgröße gegen T: Gleichung, Formel für G(n,p) (liegt darauf), regulär, Zwei-Grade-Netz; optional eingefrorene Simulation (nur ⟨k⟩ = 8)."""
    fig = go.Figure()
    stile = {"gleichung": ("Gleichung (R0 = ⟨k⟩T)", C.COLOR_GLEICHUNG, "solid", 5), "poisson": ("Formel, G(n,p) (Poisson)", C.COLOR_FORMEL, "dash", 2.5),
             "regulaer": ("Formel, regulär", C.COLORS_TYP["reg"], "solid", 3), "zwei": ("Formel, Zwei-Grade-Netz (nur Formel)", C.COLOR_BEDINGT, "dot", 3)}
    for key, (name, farbe, dash, breite) in stile.items():
        fig.add_trace(go.Scatter(x=list(Ts), y=list(kurven[key]), mode="lines", name=name, line=dict(color=farbe, dash=dash, width=breite)))
    if simulation:
        for typ, (xs, ys) in simulation.items():
            fig.add_trace(go.Scatter(x=list(xs), y=list(ys), mode="markers", name=f"Simulation N = 10 000, {'regulär' if typ == 'reg' else 'G(n,p)'}",
                                     marker=dict(color=C.COLORS_TYP[typ], size=7, symbol="x" if typ == "reg" else "circle-open")))
    _vline(fig, T_marke, f"T = {T_marke:.3f}".replace(".", ","), "rgba(80,80,80,0.9)")
    fig.update_xaxes(title_text="Weitergabewahrscheinlichkeit T", range=[float(min(Ts)), float(max(Ts))])
    fig.update_yaxes(title_text="Endgröße (Anteil der Knoten)", range=[0, 1.05])
    return _base(fig)
