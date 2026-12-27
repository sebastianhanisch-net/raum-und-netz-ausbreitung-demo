"""Raum und Netz: die Schwelle verschiebt sich - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Die Gleichung für den Mittelwert sagt voraus, ab welcher Weitergabewahrscheinlichkeit sich eine Ansteckung ausbreitet. Hier wird sie gegen ein Gitter (Torus) und gegen
Netze mit gleichem Mittelgrad gemessen. Aufbau und Regeln stehen im DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import math

import numpy as np
import streamlit as st

import rna_constants as C
import rna_evaluation as ev
import rna_formeln as F
import rna_perkolation as P
from rna_evaluation import fmt
from rna_layout import dunkles_design, kopf_css
from rna_pdf_export import bericht
from rna_presets import (
    SETTING_SPECS,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from rna_visualization import (
    build_ba_n,
    build_endgroesse,
    build_formelreihe,
    build_gegenfall,
    build_kippkurve,
    build_netz,
    build_spannweite,
)

st.set_page_config(page_title="Raum und Netz – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner="Gitter wird gerechnet …")
def _gitter(L, art, t_lo, t_hi, real, seed):
    return ev.analysiere_gitter(L, art, t_lo, t_hi, real, seed)


@st.cache_data(show_spinner="Netz wird gerechnet …")
def _netz(typ, N, t_lo, t_hi, real, seed):
    return ev.analysiere_netz(typ, N, t_lo, t_hi, real, seed)


@st.cache_data(show_spinner=False)
def _gegenfall(c, beta, gamma):
    return ev.gegenfall(c, beta, gamma)


@st.cache_data(show_spinner=False)
def _gegenfall_kurven(c):
    Ts = [round(float(t), 4) for t in np.arange(0.02, 0.9801, 0.01)]
    pk = {"poisson": F.gradverteilung_poisson(float(c)), "regulaer": F.gradverteilung_regulaer(c), "zwei": F.gradverteilung_zwei_grade(c)}
    kurven = {"gleichung": [F.gleichung(c * t) for t in Ts]}
    for key, p in pk.items():
        kurven[key] = [F.formel_S(p, t) for t in Ts]
    return Ts, kurven


@st.cache_data(show_spinner=False)
def _tabellen_schwellen(art, niveau):
    return ev.tabelle_schwellen(art, niveau)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in rna_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🕸️ Raum und Netz: die Schwelle verschiebt sich")
st.markdown(
    """
Die **Gleichung für den Mittelwert** ist eine einzige Kurve für den Anteil der Angesteckten, ganz ohne Zufall: **r = 1 − exp(−R0·r)** mit **R0 = ⟨k⟩·T**
(⟨k⟩ der mittlere Grad, T die Wahrscheinlichkeit, mit der ein Angesteckter einen Nachbarn ansteckt). Sie nimmt an, dass jeder jeden gleich oft trifft, und sagt eine
Ausbreitung ab **R0 = 1** voraus. Hier prüfen wir, was von dieser Schwelle bleibt, wenn die Ansteckung nur zwischen **Nachbarn auf einem Gitter** oder in einem **Netz** läuft.
Das Ergebnis hängt unter anderem an zwei Dingen, die man leicht übersieht: **was man „Ausbruch“ nennt** (Größe und Niveau) und **wie die Grade im Netz verteilt sind**.

Weiter unten: die fünf **🔬 Experimente** (Gitter, Netz, Gradverteilung, Gegenfall), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wann-kippt-die-ausbreitung-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Die **Gleichung für den Mittelwert** sagt, ab welcher Weitergabewahrscheinlichkeit sich eine Ansteckung ausbreitet. Sie nimmt an, dass jeder jeden gleich oft trifft. Hier läuft die Ansteckung nur zwischen Nachbarn, auf einem **Gitter** oder in einem **Netz**, und jeder Angesteckte hat bei jedem Nachbarn genau einen Versuch. Auf dem Gitter braucht es mehr, als die Gleichung sagt, weil der Weg zurück nichts bringt und sich Wege treffen. Wo die **Schwelle** liegt, hängt davon ab, was man einen Ausbruch nennt und wie groß das Gitter ist. In Netzen hängt der Beginn davon ab, wie ungleich die Kontakte verteilt sind. Alle Gitter und Netze sind erfunden.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/wann-kippt-die-ausbreitung-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Ansteckung hier", expanded=True):
    st.markdown(
        """
1. **Ein zufälliger Anfangsknoten** ist angesteckt. Jeder Angesteckte gibt die Ansteckung **einmal** an jeden Nachbarn weiter, mit Wahrscheinlichkeit **T**, und ist danach genesen;
   jede Kante entscheidet unabhängig (eine Münze je Kante). Eine Zeitachse gibt es nicht.
2. **Endgröße** = Zahl der Knoten, die so insgesamt angesteckt werden. Als **Ausbruch** zählt eine Endgröße von mindestens **θ Prozent aller Knoten** (hier 1, 5, 20 oder 50 %).
3. **Schwelle** = das T, bei dem die Wahrscheinlichkeit eines Ausbruchs das Niveau **0,5** erreicht; **Einsatz** = das T beim Niveau **0,05**. Beide gelten nur mit Niveau, θ und Größe.
4. Gemessen wird auf einem **Torus** (Gitter ohne Rand, 4 oder 8 Nachbarn) und auf **Netzen** mit mittlerem Grad 8 (zufällig regulär, Zufallsgraph G(n,p), Barabási-Albert),
   gegen die Gleichung für den Mittelwert und gegen die **Perkolationsformel** (die genaue Rechnung für ein baumartiges Netz mit gegebener Gradverteilung).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Gitter (Experiment 1 und 2)")
    L = st.select_slider("Kantenlänge L (Torus L × L)", options=list(C.L_OPTIONEN), key="g_l",
                         help="16 bis 64 werden live gerechnet (wenn der Kostenzähler es erlaubt), 128 und 256 nur als eingefrorene Messung.")
    frozen_L = L in C.L_FROZEN
    art = st.radio("Nachbarschaft", list(C.ARTEN), key="g_art", horizontal=True, format_func=lambda a: f"{a}er (Grad {a})")
    theta = st.select_slider("Ausbruch ab θ Prozent der Knoten", options=list(C.PCTS), key="g_theta", format_func=lambda p: f"{p} %",
                             help="Eine Endgröße ab θ·N Knoten zählt als Ausbruch. Bei weniger als 10 Knoten (θ·N < 10) ist θ gesperrt.")
    niveau = st.select_slider("Niveau von P(Ausbruch)", options=list(C.NIVEAUS), key="g_niveau", format_func=lambda x: fmt(x, 2),
                              help="0,5 ist die Schwelle, 0,05 der Einsatz (immer mit θ und L nennen).")
    t_lo = st.slider("T von", *bounds("g_t_lo"), step=C.T_SLIDER[2], key="g_t_lo", format="%.3f", disabled=frozen_L,
                     help="Untere Grenze des T-Bereichs; 16 gleichmäßig verteilte Werte von T. Bei eingefrorener Messung steht der Bereich fest (4er: 0,20 bis 0,60, 8er: 0,08 bis 0,34).")
    t_hi = st.slider("T bis", *bounds("g_t_hi"), step=C.T_SLIDER[2], key="g_t_hi", format="%.3f", disabled=frozen_L, help="Obere Grenze des T-Bereichs.")
    g_real = st.slider("Realisierungen je T", *bounds("g_real"), step=C.REAL_STEP, key="g_real", disabled=frozen_L,
                       help="Münzsätze je T. Bei eingefrorener Messung steht die Zahl fest (100 bei L = 256, 200 bei L = 128).")
    t_end = st.slider("T für die Endgröße (Reiter 2)", *bounds("g_t_end"), step=C.T_SLIDER[2], key="g_t_end", format="%.3f",
                      help="Es gilt der nächste gemessene Wert von T.")
    st.header("⚙️ Netz (Experiment 3 bis 5)")
    n_typ = st.selectbox("Netztyp (mittlerer Grad 8)", ["reg", "gnp", "ba"], key="n_typ", format_func=lambda t: ev.NM_NAMEN[t])
    n_n = st.select_slider("Knotenzahl N", options=list(C.NETZ_N_OPTIONEN), key="n_n", format_func=lambda n: f"{n:,}".replace(",", " "),
                           help="500, 1000 und 2000 live (Kostenzähler), 10 000 nur eingefroren (Mittel über 10 bis 20 Graphen).")
    frozen_N = n_n not in C.NETZ_N_LIVE
    n_t_lo = st.slider("T von (Netz)", *bounds("n_t_lo"), step=C.T_SLIDER[2], key="n_t_lo", format="%.3f", disabled=frozen_N,
                       help="Untere Grenze des T-Bereichs der Live-Reihe; die eingefrorene Messung hat ihr festes Raster.")
    n_t_hi = st.slider("T bis (Netz)", *bounds("n_t_hi"), step=C.T_SLIDER[2], key="n_t_hi", format="%.3f", disabled=frozen_N, help="Obere Grenze des T-Bereichs der Live-Reihe.")
    n_real = st.slider("Realisierungen je T (Netz)", *bounds("n_real"), step=C.REAL_STEP, key="n_real", disabled=frozen_N,
                       help="Münzsätze je T für den einen Graphen; bei eingefrorener Messung stehen 100 fest.")
    st.markdown("**Gegenfall (Experiment 5)**")
    e_c = st.slider("Mittelgrad c", *bounds("e_c"), step=1, key="e_c", help="Mittlerer Grad des Gegenfalls (Poisson, regulär, Zwei-Grade-Netz).")
    e_beta = st.slider("Ansteckungsrate β", *bounds("e_beta"), step=C.BETA[2], key="e_beta", format="%.2f", help="T = β/(β+γ).")
    e_gamma = st.slider("Genesungsrate γ", *bounds("e_gamma"), step=C.GAMMA[2], key="e_gamma", format="%.1f", help="T = β/(β+γ).")
    st.markdown("**Zufall**")
    seed = st.number_input("Zufalls-Seed (Live-Läufe)", *bounds("seed_input"), key="seed_input", step=1,
                           help="Graph und Münzen der Live-Läufe. Die eingefrorenen Messungen haben eigene Zufalls-Seeds (README).")
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)

sync_query_params({key: st.session_state[key] for key in SETTING_SPECS})

t_lo, t_hi = round(float(t_lo), 4), round(float(t_hi), 4)
n_t_lo, n_t_hi = round(float(n_t_lo), 4), round(float(n_t_hi), 4)
t_end = round(float(t_end), 4)
pdf_texte = []   # (Überschrift, Text) für den PDF-Bericht

# ================================================================ Kernfrage und Experiment 1
st.markdown("## ❓ Kernfrage: Wo kippt das Gitter, wenn die Gleichung 1/⟨k⟩ sagt?")
st.subheader("🔬 Experiment 1: Wo kippt das Gitter?")
theta_eff = theta
if not ev.theta_erlaubt(theta, L):
    theta_eff = next(p for p in C.PCTS if ev.theta_erlaubt(p, L))
    st.warning(f"θ = {theta} % von N = {L * L} Knoten wären nur {P.knoten_schwelle(theta, L * L)} Knoten (unter {C.THETA_MIN_KNOTEN}): gesperrt, es gilt θ = {theta_eff} %.")
else:
    st.caption(f"θ = {theta} % von N = {L * L} sind mindestens {P.knoten_schwelle(theta, L * L)} Knoten.")
if t_hi <= t_lo:
    st.caption(f"T bis ist nicht größer als T von: es gilt der Bereich {fmt(t_lo, 3)} bis {fmt(ev.t_bereich(t_lo, t_hi)[1], 3)}.")

ga = _gitter(int(L), int(art), t_lo, t_hi, int(g_real), int(seed))
if ga.hinweis:
    (st.warning if ga.quelle in ("zu_teuer", "fehlt") else st.caption)(ga.hinweis)

if ga.reihe is not None:
    r = ga.reihe
    alle = P.schwellen(r, float(niveau))
    kreuz = {p: k for p, k in alle.items() if ev.theta_erlaubt(p, L)}
    kind, text = ev.verdict_schwelle(int(L), int(art), float(niveau), kreuz, ev.quelle_text(ga))
    m1, m2, m3 = st.columns(3)
    m1.metric("Gleichung sagt", fmt(1.0 / art), delta="R0 = ⟨k⟩T = 1", delta_color="off")
    k_akt = alle[theta_eff]
    m2.metric(f"Gitter, θ = {theta_eff} %, Niveau {fmt(niveau, 2)}", fmt(k_akt.t) if k_akt.status == "ok" else "–",
              delta=f"{k_akt.t - 1.0 / art:+.3f}".replace(".", ",") + " gegen die Gleichung" if k_akt.status == "ok" else None, delta_color="off")
    sp = P.spannweite(kreuz) if len(kreuz) > 1 else math.nan
    m3.metric("Spannweite der Definitionen", fmt(sp), delta="größte minus kleinste Schwelle", delta_color="off")
    getattr(st, kind)(text)
    pdf_texte.append(("Experiment 1: Schwelle des Gitters", text))
    tab1, tab2 = st.tabs(["Schwelle", "Endgröße"])
    with tab1:
        st.plotly_chart(build_kippkurve(r, int(art), float(niveau), theta_eff), width="stretch", key="kipp_chart")
        st.caption("P(Ausbruch) gegen T für die vier Definitionen (dicke Linie: gewähltes θ). Waagerecht das Niveau; senkrecht, wenn im Bereich: die Gleichung (1/⟨k⟩) und die Baumschwelle (1/(⟨k⟩ − 1)).")
    with tab2:
        Tg, g_val, unb, bed = ev.endgroesse_zeile(r, int(art), t_end, theta_eff)
        gl_diff = [F.gleichung(art * t) - u for t, u in zip(r.Ts, r.mittel)]
        gl_bed = [F.gleichung(art * t) - b if not math.isnan(b) else math.nan for t, b in zip(r.Ts, r.bedingt(theta_eff))]
        kind2, text2 = ev.verdict_endgroesse(Tg, g_val, unb, bed, theta_eff, int(art), int(L), ev.vorzeichenwechsel(r.Ts, gl_bed), ev.vorzeichenwechsel(r.Ts, gl_diff))
        st.plotly_chart(build_endgroesse(r, int(art), theta_eff, Tg), width="stretch", key="end_chart")
        getattr(st, kind2)(text2)
        pdf_texte.append(("Experiment 1, Reiter Endgröße", text2))
        st.caption("Derselbe Lauf wie links, kein zweiter Rechenlauf. **Unbedingt** zählt jede Realisierung mit (ohne Ausbruch ist die Endgröße klein); **bedingt** nur die Ausbrüche ab θ.")

tabelle = _tabellen_schwellen(int(art), float(niveau)) if C.L_FROZEN_JE_ART[int(art)] else {}
if tabelle:
    with st.expander("Eingefrorene Messung: die Schwelle gegen L (alle vier Definitionen)", expanded=False):
        st.plotly_chart(build_spannweite(tabelle, int(art), float(niveau)), width="stretch", key="spann_chart")
        zeilen = []
        for Lx, kz in tabelle.items():
            zeilen.append({"L": Lx, **{f"θ = {p} %": fmt(kz[p].t) for p in C.PCTS}, "Spannweite": fmt(P.spannweite(kz))})
        st.table(zeilen)
        st.caption(f"{art}er-Torus, Niveau {fmt(niveau, 2)}: Messung dieser Demo (data/rna_tables.json, Erzeuger tools/rna_make_tables.py), 800 / 400 / 200 / 100 Realisierungen je T "
                   "für L = 32 / 64 / 128 / 256 (4er; 8er bis L = 128). Die Spannweite fällt mit L; bei endlichem L gibt es „die“ Schwelle des Gitters nicht (der Grenzwert L → ∞ ist hier nicht gemessen).")

st.markdown("---")

# ================================================================ Experiment 3
st.subheader("🔬 Experiment 3: Netz mit gleichem Mittelgrad, andere Schwelle")
na = _netz(n_typ, int(n_n), n_t_lo, n_t_hi, int(n_real), int(seed))
if na.hinweis:
    (st.warning if na.quelle == "zu_teuer" else st.caption)(na.hinweis)
netz_k1 = netz_k2 = netz_formel = netz_gemessen = netz_gleich = math.nan
if na.quelle == "live":
    m = na.live
    netz_k1, netz_k2, netz_formel, netz_gemessen, netz_gleich = m.k1, m.k2, m.formel_einsatz, m.einsatz.t, m.gleichung_einsatz
    quelle3 = f"live, {m.real} Realisierungen je T, {len(m.Ts)} Werte von T, kleinster Abstand {ev.raster_text(m.Ts)}, ein Graph"
    kind3, text3 = ev.verdict_netz(n_typ, int(n_n), m.einsatz.t, m.formel_einsatz, m.gleichung_einsatz, m.k2, m.real, quelle3, ev.referenz_n1000_text())
    c1, c2, c3 = st.columns(3)
    c1.metric("Einsatz (Niveau 0,05)", fmt(m.einsatz.t, 4), delta="gemessen, dieser Graph", delta_color="off")
    c2.metric("Perkolationsformel", fmt(m.formel_einsatz, 4), delta="Gradverteilung dieses Graphen", delta_color="off")
    c3.metric("Gleichung", fmt(m.gleichung_einsatz, 4), delta="R0 = ⟨k⟩T = Niveau", delta_color="off")
    getattr(st, kind3)(text3)
    pdf_texte.append(("Experiment 3: Netz", text3))
    st.plotly_chart(build_netz(m.Ts, m.P, m.S, m.G, m.einsatz.t), width="stretch", key="netz_chart")
    st.caption("Gemessen: P(Endgröße ≥ 5 % von N) für diesen einen Graphen. Blau gestrichelt die Perkolationsformel mit der Gradverteilung dieses Graphen, rot die Gleichung für den Mittelwert; waagerecht die Niveaus 0,05 und 0,25.")
elif na.quelle == "eingefroren":
    g = ev.netz_gemittelt(na)
    netz_k1, netz_k2, netz_formel, netz_gemessen, netz_gleich = g["k1"], g["k2"], g["formel"], g["einsatz"], g["gleichung"]
    kind3, text3 = ev.verdict_netz_gemittelt(n_typ, int(n_n), g["einsatz"], g["formel"], g["gleichung"], g["n"], g["negativ"], 100)
    c1, c2, c3 = st.columns(3)
    c1.metric("Einsatz (Niveau 0,05)", fmt(g["einsatz"], 4), delta=f"Mittel über {g['n']} Graphen", delta_color="off")
    c2.metric("Perkolationsformel", fmt(g["formel"], 4), delta="Gradverteilung je Graph", delta_color="off")
    c3.metric("Gleichung", fmt(g["gleichung"], 4), delta="R0 = ⟨k⟩T = Niveau", delta_color="off")
    getattr(st, kind3)(text3)
    pdf_texte.append(("Experiment 3: Netz", text3))
    st.plotly_chart(build_netz(g["Ts"], g["P"], g["S"], g["G"], g["einsatz"], P_name=f"gemessen, Mittel über {g['n']} Graphen"), width="stretch", key="netz_chart")
    st.caption("Eingefrorene Messung: Mittel über die Graphen auf dem festen T-Raster der Messung (feiner um den Einsatz). Formel und Gleichung ebenfalls als Mittel der Graphen.")

with st.expander("Eingefrorene Messung: Einsatz je Netztyp (Mittel über 10 bis 20 Graphen)", expanded=False):
    for profil, n_label in (("10k", "N = 10 000"), ("1k", "N = 1000")):
        zeilen = ev.netz_tabellenzeilen(profil)
        if not zeilen:
            continue
        st.markdown(f"**{n_label}, Niveau 0,05 und 0,25, 100 Realisierungen je Graph und T**")
        st.table([{"Netztyp": ev.NM_NAMEN[z["typ"]], "Graphen": z["graphen"], "⟨k²⟩": fmt(z["k2"], 1), "T_het": fmt(z["t_het"], 4), "Einsatz": fmt(z["einsatz"], 4),
                   "Formel": fmt(z["formel"], 4), "Einsatz − Formel": fmt(z["diff"], 4), "Vorzeichen (neg./pos.)": f"{z['negativ']} / {z['positiv']}",
                   "Einsatz 0,25 − Formel": fmt(z["diff25"], 4)} for z in zeilen])
    st.caption("Einsatz = T mit P(Endgröße ≥ 5 % von N) = 0,05; Formel = Perkolationsformel mit der gemessenen Gradverteilung des Graphen, Wurzel ohne Raster. "
               "T_het ist die Schwelle dieser Formel für die gemessene Gradverteilung (als unendliches Netz gerechnet).")

st.markdown("---")

# ================================================================ Experiment 4
st.subheader("🔬 Experiment 4: Gleicher Mittelgrad, andere Gradverteilung (⟨k²⟩ gegen ⟨k⟩² + ⟨k⟩)")
if not math.isnan(netz_k1):
    reihe4 = ev.formelreihe(netz_k1, netz_k2)
    st.plotly_chart(build_formelreihe(reihe4, netz_gemessen if not math.isnan(netz_gemessen) else None, netz_gleich), width="stretch", key="formel_chart")
    kind4, text4 = ev.verdict_gradverteilung(netz_k1, netz_k2, netz_formel, netz_gemessen, netz_gleich, ev.vergleich_verteilungen())
    getattr(st, kind4)(text4)
    pdf_texte.append(("Experiment 4: Gradverteilung", text4))
    st.caption(f"Die drei Schwellen für denselben Graphen (live: der Graph aus Experiment 3; eingefroren: Mittel über die Graphen). "
               f"Die Schwelle der Formel ist genau dann 1/⟨k⟩, wenn ⟨k²⟩ = ⟨k⟩² + ⟨k⟩ ist (die Varianz des Grades gleich dem Mittel; Poisson ist ein Beispiel, hier {fmt(netz_k1 * netz_k1 + netz_k1, 0)}). "
               "⟨k⟩/⟨k²⟩ ist die SIS-Schwelle einer anderen Aufgabe und steht nur zur Abgrenzung da.")
else:
    st.info("Für diese Einstellung gibt es keinen Graphen (Experiment 3 hat keine Messung): weniger Realisierungen oder eine kleinere Knotenzahl wählen.")
ba_reihe = ev.ba_n_reihe()
if ba_reihe:
    with st.expander("Eingefrorene Messung: Barabási-Albert über N und Streuung zwischen den Graphen", expanded=False):
        st.plotly_chart(build_ba_n([(n, k2, th, e) for n, k2, th, e, _g in ba_reihe]), width="stretch", key="ba_chart")
        st.table([{"N": f"{n:,}".replace(",", " "), "Graphen": gz, "⟨k²⟩": fmt(k2, 1), "T_het": fmt(th, 4), "Einsatz (Niveau 0,05)": fmt(e, 4)} for n, k2, th, e, gz in ba_reihe])
        r_ba = ev.pearson_ba_k2_einsatz()
        st.caption(f"BA, m = 4: ⟨k²⟩ und T_het hängen stark von N ab, der Einsatz kaum. Über die 20 BA-Graphen bei N = 10 000 (⟨k⟩ nahezu konstant, 7,9968) "
                   f"liegt die Korrelation zwischen ⟨k²⟩ und Einsatz bei {fmt(r_ba, 2)}: ein Befund über diese Graphen, keine Regel für andere.")

st.markdown("---")

# ================================================================ Experiment 5
st.subheader("🔬 Experiment 5: Gegenfall – wann genügt die Gleichung?")
gf = _gegenfall(int(e_c), round(float(e_beta), 4), round(float(e_gamma), 4))
Ts5, kurven5 = _gegenfall_kurven(int(e_c))
sim5 = ev.simulation_fuer_gegenfall() if int(e_c) == C.MITTELGRAD else None
st.plotly_chart(build_gegenfall(Ts5, kurven5, gf["T"], sim5), width="stretch", key="gegen_chart")
kind5, text5 = ev.verdict_gegenfall(int(e_c), gf["T"], gf["poisson"], gf["gleichung"], gf["regulaer"])
getattr(st, kind5)(text5)
zeile5 = ev.zeile_verwechslung(int(e_c), float(e_beta), float(e_gamma), gf["T"], gf["gleichung"], gf["verwechslung"], gf["poisson"])
st.markdown(zeile5)
pdf_texte += [("Experiment 5: Gegenfall", text5), ("Experiment 5: Verwechslung", zeile5)]
st.caption(f"Zwei-Grade-Netz (Grade c − 2 und c + 4, Anteile 2/3 und 1/3): ⟨k²⟩ = {fmt(gf['k2_zwei'], 1)}, Poisson {fmt(gf['k2_poisson'], 1)}; gleiche Schwelle nur bei c = 8. "
           f"Bei c = 8 haben beide ⟨k²⟩ = 72 und dieselbe Schwelle 1/8, aber nicht dieselbe Kurve. Das Zwei-Grade-Netz ist nur als Formel gerechnet, nicht simuliert; "
           f"die eingefrorene Simulation (Kreuze, Kreise) gibt es nur für ⟨k⟩ = 8 (regulär und G(n,p), N = 10 000, Mittel über 10 Graphen).")

st.markdown("---")

# ================================================================ Grenzen
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Weitergabe einmal je Kante mit Wahrscheinlichkeit T (Münzmodell)** | Mit gemeinsamer exponentieller Dauer je Knoten (Markov-SIR, T = β/(β+γ)) ist auf zufälligen, lokal baumartigen Netzen (unendlich groß) die Endgröße im Ausbruch gleich (Literatur, hier nicht gemessen; für das Gitter nicht belegt), die **Ausbruchswahrscheinlichkeit nicht**: auf dem Baum mit Grad 4 und T = ½ 0,854 gegen 0,663 (gerechnet, Test `test_handbeispiele`). | Zeitverlauf: die Demo „Gut durchmischt: Gleichung gegen Agenten“ |
| **Torus ohne Rand, Netze ohne Clusterung** | Mit Dreiecken (gemessen in der Paarnäherungs-Demo) gelten Perkolationsformel und Baumschwelle nicht mehr; für Gradkorrelationen und für einen Rand gibt es hier keine Messung. | die Demo „Dazwischen: die Paarnäherung“ |
| **BA ist kein Konfigurationsmodell** | Die Formel nimmt Grade als unabhängig an; bei BA liegt der große Fehler in der **Schwelle** der Formel (T_het gegen Einsatz), die Kurve trifft bei Niveau 0,25 viel besser als am Einsatz. | – |
| **Mittelgrad 8, N = 500 bis 10 000** | Nur ⟨k⟩ = 8 ist gemessen; bei N = 1000 liegen regulär und G(n,p) im Einsatz gemessen unter der Formel (s. Experiment 3). | – |
| **Kein Befund über Seuchen, Wälder oder reale Netze** | Gitterzellen und Knoten sind ein Modell; die Zahlen gelten für diese Modelle, Größen und Definitionen. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wann-kippt-die-ausbreitung-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Netz (Gitter oder Graph) mit mittlerem Grad $\langle k\rangle$ und die Weitergabewahrscheinlichkeit $T$. Gesucht sind der Anteil der Angesteckten (Endgröße) und das $T$, ab dem eine Ausbreitung beginnt.

| Symbol | Bedeutung |
|---|---|
| $T$ | Wahrscheinlichkeit, dass ein Angesteckter einen Nachbarn ansteckt (einmal je Kante) |
| $\langle k\rangle$, $\langle k^2\rangle$ | Mittel von Grad und Grad im Quadrat über alle Knoten |
| $R_0$ | $\langle k\rangle\,T$: mittlere Zahl der Ansteckungen je Angesteckten im gut durchmischten Fall |
| $r$ | Endgröße als Anteil der Knoten in der Gleichung für den Mittelwert |
| $G_0, G_1$ | erzeugende Funktionen der Gradverteilung und des Grades am Ende einer Kante |
| $\theta$, $N$ | Ausbruchsdefinition (Anteil von $N$) und Knotenzahl |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/wann-kippt-die-ausbreitung-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Netz (Gitter oder Graph) mit mittlerem Grad $\langle k\rangle$ und die Weitergabewahrscheinlichkeit $T$. Gesucht sind der Anteil der Angesteckten
(Endgröße) und das $T$, ab dem eine Ausbreitung beginnt.

| Symbol | Bedeutung |
|---|---|
| $T$ | Wahrscheinlichkeit, dass ein Angesteckter einen Nachbarn ansteckt (einmal je Kante); $T = \beta/(\beta+\gamma)$ bei Rate $\beta$ und Genesungsrate $\gamma$ |
| $\langle k\rangle$, $\langle k^2\rangle$ | Mittel von Grad und Grad im Quadrat über alle Knoten |
| $R_0$ | $\langle k\rangle\,T$: mittlere Zahl der Ansteckungen je Angesteckten im „gut durchmischten“ Fall |
| $r$ | Endgröße als Anteil der Knoten |
| $G_0, G_1$ | erzeugende Funktionen der Gradverteilung und des Grades am Ende einer Kante |
| $\theta$, $N$ | Ausbruchsdefinition (Anteil von $N$) und Knotenzahl |

**Das „Mittelfeld“ (Gleichung für den Mittelwert).** Jeder trifft jeden gleich oft: $r = 1 - e^{-R_0 r}$ mit $R_0 = \langle k\rangle T$; eine Lösung $r > 0$ gibt es nur für $R_0 > 1$, also ab
$T = 1/\langle k\rangle$. (Gemeint ist die Gleichung für den Mittelwert, nicht das Stellplatzfeld einer Lagerdemo.)

**SIR mit einmaliger Weitergabe = Bond-Perkolation.** Jede Kante ist unabhängig mit Wahrscheinlichkeit $T$ offen; die Endgröße ist der Cluster des Anfangsknotens im Graphen der offenen Kanten.
Die Erwartung über den Anfangsknoten ist exakt $\sum_c s_c^2/N^2$ über die Cluster $c$ (unbedingt) bzw. nur über Cluster mit $s_c \ge \theta N$ (bedingt, geteilt durch $P_\theta$).
Auf dem unendlichen Quadratgitter mit 4 Nachbarn liegt die Schwelle der Bond-Perkolation genau bei $1/2$ (Satz von Kesten); die gemessenen Schwellen gelten für endliche Tori.

**Perkolationsformel (Konfigurationsmodell, unendlich, baumartig; Newman 2002).**
$$v = 1 - T + T\,G_1(v), \qquad S = 1 - G_0(v), \qquad T_c = \frac{\langle k\rangle}{\langle k^2\rangle - \langle k\rangle} = \frac{1}{\kappa - 1},\quad \kappa = \frac{\langle k^2\rangle}{\langle k\rangle}.$$
Die Schwelle $T_c$ ist genau dann $1/\langle k\rangle$, wenn $\langle k^2\rangle = \langle k\rangle^2 + \langle k\rangle$ gilt (die Varianz des Grades gleich dem Mittel; Poisson ist ein Beispiel, das Zwei-Grade-Netz mit $c = 8$ ein anderes). Bei Poisson-Graden ist die Formel mit $R_0 = \langle k\rangle T$ **gleich der Gleichung**
(Formel gegen Formel, keine Messung). Nicht verwechseln mit $\langle k\rangle/\langle k^2\rangle$, der SIS-Schwelle einer anderen Aufgabe.

**Niveau.** $P_\theta(T)$ ist die Wahrscheinlichkeit einer Endgröße $\ge \theta N$. **Schwelle** = $T$ mit $P_\theta = 0{,}5$, **Einsatz** = $T$ mit $P_\theta = 0{,}05$; beide gelten nur mit Niveau, $\theta$, $L$ oder $N$,
Nachbarschaft oder Netztyp, Zahl der Realisierungen und Raster (lineare Interpolation zwischen den T-Werten).

**Literatur.** Newman (2002): Spread of epidemic disease on networks, arXiv:cond-mat/0205009 (Abschnitte II und III gelesen); Duminil-Copin (2017): Sixty years of percolation, arXiv:1712.04651 (Satz von Kesten); Molloy und Reed (1995): A critical point for random graphs with a given degree sequence (nur zitiert, nicht gelesen).
        """
    )

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen.** Münzmodell (einmalige Weitergabe, keine Zeitachse), Torus ohne Rand, Netze ohne Clusterung mit mittlerem Grad 8; die Erwartung über den Anfangsknoten wird exakt aus den Clustergrößen gerechnet.

**Grenzen.** Schwellen und Einsatz sind nur mit Niveau, θ und Größe gemessen; L = 128 und 256 und die Netze mit N = 10 000 sind **eingefrorene Messungen** (Zufalls-Seeds und Zahl der
Realisierungen in der README), live gerechnet wird nur, was der Kostenzähler (höchstens etwa 2 s lokal, Planungsgröße) erlaubt.
Die Kreuzung eines Live-Laufs ist zwischen den 16 Werten von T linear interpoliert und schwankt mit dem Zufalls-Seed. Für den Torus mit Rand, für andere Mittelgrade als 8, für Netze mit Clusterung und für die Zeit gibt es keine Messung. Molloy und Reed (1995) ist nur zitiert, nicht gelesen.

**Bekannte Probleme und Unsicherheiten.** Der Kostenzähler schätzt die Rechenzeit aus einem Modell (0,6 ms je Clusterlauf plus 0,12 µs je Münze, auf einem belasteten Rechner gemessen); auf der Streamlit Cloud ist die Rechenzeit ungemessen
(Annahme: 3- bis 5-mal so lang). Die 50-%-Schwelle liegt bei L = 256 mit 0,5010 (Standardfehler 0,0003) knapp über 0,5; was das bedeutet, wurde nicht untersucht.
        """
    )

st.markdown("---")
st.markdown("### 📄 Bericht")
if st.button("PDF-Bericht erstellen"):
    einst = [("Gitter", f"L = {L}, {art}er, θ = {theta_eff} %, Niveau {fmt(niveau, 2)}, T von {fmt(t_lo, 3)} bis {fmt(t_hi, 3)}, {g_real} Realisierungen je T ({ga.quelle})"),
             ("Netz", f"{ev.NM_NAMEN[n_typ]}, N = {n_n}, {n_real} Realisierungen je T ({na.quelle})"),
             ("Gegenfall", f"c = {e_c}, β = {fmt(e_beta, 2)}, γ = {fmt(e_gamma, 1)}"), ("Zufalls-Seed (Live-Läufe)", str(seed))]
    st.session_state["_pdf_bytes"] = bericht("Raum und Netz: die Schwelle verschiebt sich", einst, pdf_texte)
if st.session_state.get("_pdf_bytes"):
    st.download_button("⬇️ PDF herunterladen", data=st.session_state["_pdf_bytes"], file_name="raum_und_netz.pdf", mime="application/pdf", on_click="ignore")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
