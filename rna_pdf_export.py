"""Kurzer PDF-Bericht zu den gewählten Einstellungen und den Verdikten (fpdf2, Kernschrift Helvetica: Umlaute gehen, Gedankenstrich, Pfeile und griechische Buchstaben nicht)."""

from fpdf import FPDF

ERSATZ = {"–": "-", "—": "-", "−": "-", "„": '"', "“": '"', "→": "->", "≥": ">=", "≤": "<=", "≈": "ca.", " ": " ", "…": "...", "·": "*", "θ": "theta", "β": "beta", "γ": "gamma",
          "⟨": "<", "⟩": ">", "²": "^2", "₀": "0", "±": "+-", "×": "x", "λ": "lambda", "κ": "kappa", "Σ": "Summe", "‰": "Promille"}
HINWEIS = ("Die Zahlen gelten für diese Modelle: Torus ohne Rand und Netze ohne Clusterung (zufällig regulär, G(n,p), Barabási-Albert mit Mittelgrad 8), "
           "Weitergabe einmal je Kante mit Wahrscheinlichkeit T (Münzmodell, keine Zeitachse). Schwellen und Einsatz stehen immer mit Niveau, θ, Größe und Zahl der Realisierungen. "
           "Es ist kein Modell realer Seuchen, Wälder oder Netze.")


def pdf_text(text: str) -> str:
    """Auf den Zeichenvorrat der Kernschrift bringen und Markdown-Sterne entfernen."""
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.replace("**", "").encode("latin-1", "replace").decode("latin-1")


def bericht(titel: str, einstellungen, absaetze) -> bytes:
    """`einstellungen`: Liste von (Name, Wert); `absaetze`: Liste von (Überschrift, Text)."""
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()

    def zeile(text, groesse=10, fett=False, hoehe=5.5):
        pdf.set_font("Helvetica", "B" if fett else "", groesse)
        pdf.multi_cell(0, hoehe, pdf_text(text), new_x="LMARGIN", new_y="NEXT")

    zeile(titel, 15, True, 8)
    pdf.ln(2)
    zeile("Einstellungen", 12, True, 7)
    for name, wert in einstellungen:
        zeile(f"{name}: {wert}")
    for kopf, text in absaetze:
        pdf.ln(2)
        zeile(kopf, 12, True, 7)
        zeile(text)
    pdf.ln(3)
    zeile(HINWEIS, 9)
    return bytes(pdf.output())
