"""Genera las figuras SVG del libro en book/src/img/.

    python book/tools/make_figures.py

Las barras del gráfico de R6 salen de results/r6/ablaciones_r6.md (columna «Δ mBPB»).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "book/src/img"

INK, QUIET, EDGE, GRID = "#1f1f1e", "#6b6a66", "#b9b7af", "#e6e4de"
TINT, ACCENT, GOOD, BAD = "#efede8", "#2f6fd6", "#5aa86a", "#d46a6a"
FONT = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"


def svg(w, h, label, body):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' role='img' aria-label='{label}' "
            f"{FONT} font-size='13'><rect width='{w}' height='{h}' fill='#ffffff'/>"
            "<defs>"
            f"<marker id='a' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='6' markerHeight='6' orient='auto'><path d='M0 0L10 5L0 10z' fill='{EDGE}'/></marker>"
            f"<marker id='b' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='6' markerHeight='6' orient='auto'><path d='M0 0L10 5L0 10z' fill='{ACCENT}'/></marker>"
            f"</defs>{body}</svg>\n")


def text(x, y, s, size=13, weight=400, fill=INK, anchor="start"):
    return f"<text x='{x}' y='{y}' font-size='{size}' font-weight='{weight}' fill='{fill}' text-anchor='{anchor}'>{s}</text>"


def box(x, y, w, h, on=False, fill="none", dash=""):
    stroke, sw = (ACCENT, 2) if on else (EDGE, 1.25)
    fill = "#e3ecfa" if on else fill
    return f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='{fill}' stroke='{stroke}' stroke-width='{sw}' {dash}/>"


def line(d, on=False, arrow=True, color=None, width=None):
    c = color or (ACCENT if on else EDGE)
    m = (" marker-end='url(#b)'" if on else " marker-end='url(#a)'") if arrow else ""
    return f"<path d='{d}' fill='none' stroke='{c}' stroke-width='{width or (1.75 if on else 1.25)}'{m}/>"


def transformer():
    cx, W, H, nx = 200, 240, 40, 368
    rows = [(80, "Tokens", "El texto cortado en trozos, cada uno un número", False),
            (150, "Embedding", "Cada número pasa a ser un vector (320 en R7)", False),
            (250, "Atención", "Cada token mira a los anteriores y recoge lo útil", True),
            (316, "MLP", "Procesa cada token por separado", False),
            (406, "Cabeza de salida", "Un logit por cada uno de los 16.384 tokens", False),
            (476, "Softmax", "Probabilidades del siguiente token (suman 100 %)", False)]
    b = [text(24, 32, "Cada bloque refina el vector del token hasta dar probabilidades", 15, 600)]
    b.append(box(64, 206, 272, 146, fill=TINT, dash="stroke-dasharray='5 4'"))
    b.append(text(nx, 212, "Bloque: se repite N veces (12 en R5, 14 en R7)", 12.5, 600))
    for d in ("M200 100V128", "M200 170V228", "M200 270V294", "M200 336V384", "M200 426V454"):
        b.append(line(d))
    for cy, name, note, on in rows:
        b.append(box(cx - W / 2, cy - H / 2, W, H, on))
        b.append(text(cx, cy + 4, name, 13, 600, anchor="middle"))
        b.append(text(nx, cy + 4, note, 12.5, fill=QUIET))
    return svg(760, 520, "Cada bloque refina el vector del token hasta dar probabilidades", "".join(b))


def moe():
    ex, EW, EH, cyT = 410, 150, 32, 226
    b = [text(24, 30, "Cada token pasa por el experto compartido y solo 2 de los 32 especialistas", 15, 600)]
    experts = [(156, "Experto 1", False), (200, "Experto 2", True), (244, "Experto 3", False),
               (316, "Experto 31", True), (360, "Experto 32", False)]
    for cy, _, on in experts:
        b.append(line(f"M336 {cyT}L{ex} {cy}", on, arrow=on, color=None if on else GRID, width=None if on else 1))
    b.append(line("M94 202V92H410"))
    b.append(line("M164 226H194"))
    b.append(line(f"M{ex + EW} 92L608 {cyT - 8}"))
    for cy, _, on in experts:
        if on:
            b.append(line(f"M{ex + EW} {cy}L608 {cyT}", True))
    b.append(text(250, 84, "todos los tokens", 11.5, fill=QUIET, anchor="middle"))
    b.append(box(24, 202, 140, 48))
    b.append(text(94, 222, "Vector del token", 13, 600, anchor="middle"))
    b.append(text(94, 240, "320 números", 11.5, fill=QUIET, anchor="middle"))
    b.append(box(196, 202, 140, 48))
    b.append(text(266, 222, "Enrutador", 13, 600, anchor="middle"))
    b.append(text(266, 240, "puntúa los 32, elige 2", 11.5, fill=QUIET, anchor="middle"))
    b.append(box(ex, 76, EW, EH, fill=TINT))
    b.append(text(ex + EW / 2, 96, "Experto compartido", 13, 600, anchor="middle"))
    for cy, name, on in experts:
        b.append(box(ex, cy - EH / 2, EW, EH, on))
        b.append(text(ex + EW / 2, cy + 4, name, 13, 600 if on else 400, INK if on else QUIET, "middle"))
    b.append(text(ex + EW / 2, 284, "⋯", 13, fill=QUIET, anchor="middle"))
    b.append(box(608, 198, 128, 56))
    b.append(text(672, 222, "Suma", 13, 600, anchor="middle"))
    b.append(text(672, 240, "ponderada", 11.5, fill=QUIET, anchor="middle"))
    b.append(text(24, 408, "En azul, los 2 expertos elegidos para este token. Los otros 30 no hacen cálculos "
                           "y no gastan presupuesto.", 11.5, fill=QUIET))
    return svg(760, 424, "Enrutado del MoE de R7", "".join(b))


NAMES = {  # carpeta de resultados → (etiqueta, es combinación)
    "ab6_c167_ple": ("1+6+7 con PLE", True), "ab6_c167": ("1+6+7", True), "ab6_c1678": ("1+6+7+8", True),
    "ab6_c16": ("1+6", True), "ab6_p1_ngram": ("P1 n-gramas", False), "ab6_p6_bloque": ("P6 bloque", False),
    "ab6_p7_salida": ("P7 salida", False), "ab6_p8_sqrt": ("P8 bajada sqrt 25 %", False),
    "ab6_p4b_ple_canon": ("P4b PLE + canónicos", False), "ab6_p4b_ple": ("P4b PLE", False),
    "ab6_p4_pares": ("P4 pares y trigramas", False), "ab6_p5_copia": ("P5 copia nula, 2 cabezas", False),
    "ab6_p3_forma": ("P3 forma 16 × 640", False), "ab6_p2_normuon_lote25": ("NorMuon, lote 25", False),
    "ab6_p8_sqrt045": ("Bajada sqrt 45 %", False), "ab6_todas": ("Todas juntas", True),
    "ab6_p2_normuon": ("P2 NorMuon, lote 32", False),
}


def ablation_rows():
    rows = []
    for ln in (ROOT / "results/r6/ablaciones_r6.md").read_text().splitlines():
        cells = [c.strip() for c in ln.split("|")]
        if len(cells) > 6 and cells[1] in NAMES:
            name, combo = NAMES[cells[1]]
            rows.append((name, combo, float(cells[5].replace(",", "."))))
    return sorted(rows, key=lambda r: r[2])


def fmt(v):
    return ("+" if v > 0 else "") + f"{v:.1f}".replace(".", ",").replace("-", "−")


def ablations():
    rows = ablation_rows()
    x0, k = 430, 7.1
    X = lambda v: x0 + v * k
    Y = lambda i: 112 + i * 24
    y_end = Y(len(rows) - 1) + 16
    b = [text(24, 30, "Solo tres piezas mejoran; juntas bajan 21 mBPB y todas a la vez empeoran", 15, 600),
         text(24, 52, "Cambio de BPB interno frente al control R5 (1,4714), en mBPB. Negativo = mejor. "
                      "600 pasos, 15 M de tokens.", 12, fill=QUIET),
         text(24, 72, "Verde mejora, rojo empeora. Franja gris: ruido entre semillas (±2 mBPB). "
                      "En negrita, combinaciones.", 12, fill=QUIET),
         f"<rect x='{X(-2)}' y='96' width='{4 * k}' height='{y_end - 96}' fill='{TINT}'/>"]
    for t in (-20, -10, 0, 10, 20, 30, 40):
        c, w = (EDGE, 1.25) if t == 0 else (GRID, 1)
        b.append(f"<line x1='{X(t)}' x2='{X(t)}' y1='96' y2='{y_end}' stroke='{c}' stroke-width='{w}'/>")
        b.append(text(X(t), y_end + 18, f"+{t}" if t > 0 else str(t).replace("-", "−"), 11.5, fill=QUIET,
                      anchor="middle"))
    for i, (name, combo, d) in enumerate(rows):
        y = Y(i)
        b.append(text(236, y + 4, name, 12.5, 600 if combo else 400, anchor="end"))
        b.append(f"<rect x='{min(X(0), X(d))}' y='{y - 8}' width='{max(1, abs(d) * k)}' height='16' rx='2' "
                 f"fill='{GOOD if d < 0 else BAD}' fill-opacity='0.6'><title>{name}: {fmt(d)} mBPB</title></rect>")
        b.append(text(X(0) + 6 if d < 0 else X(d) + 6, y + 4, fmt(d), 11.5))
    return svg(760, y_end + 40, "Cambio de BPB de cada variante de R6 frente al control", "".join(b))


if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    for name, fn in (("transformer", transformer), ("moe", moe), ("ablaciones_r6", ablations)):
        (IMG / f"{name}.svg").write_text(fn(), encoding="utf-8")
        print("ok", name)
