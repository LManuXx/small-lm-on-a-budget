#!/usr/bin/env python3
"""Tabla resumen de las ablaciones de R6 (resultados/ab6_*) en Markdown.

  python golfo/r6/resumir_ablaciones.py > resultados/ablaciones_r6.md

Lee resumen.json de cada variante (o el último corte de log.jsonl si no terminó), los fallos de
resultados/ab6_estado.tsv y compara con el control ab6_control y con ab_tau0 (R5, 1,4710).
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "resultados"
LANGS = ("es", "ca", "gl", "eu")


def load(run):
    out = {"nombre": run.name}
    summary = run / "resumen.json"
    lines = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines() if x.strip()] if (run / "log.jsonl").exists() else []
    if summary.exists():
        out.update(json.loads(summary.read_text()))
        out["estado"] = "ok"
    else:
        cuts = [x for x in lines if "corte" in x]
        if cuts:
            out.update(cuts[-1])
        out["estado"] = f"incompleta ({cuts[-1]['corte']})" if cuts else "sin cortes"
    train = [x["tokens_por_s"] for x in lines if "corte" not in x and x.get("paso", 0) > 3]
    out["tok_s_entreno"] = round(statistics.median(train)) if train else None
    receta = run / "receta.json"
    if receta.exists():
        r = json.loads(receta.read_text())
        out["args"], out["parametros"], out["flops"], out["flops_6nd"] = r["args"], r["parametros"], r["flops"], r["flops_6nd"]
    return out


def flags(args):
    if not args:
        return ""
    keys = ("piezas", "semilla", "lote", "micro", "bajada", "cooldown", "copia_como_r5", "normuon", "mlp", "capas", "d", "kv")
    shown = []
    for k in keys:
        v = args.get(k)
        if k in ("micro",) or v in (None, "", False):
            continue
        if k in ("lote", "semilla", "bajada", "cooldown", "capas", "d", "mlp", "kv") and v == {"lote": 25, "semilla": 101,
                "bajada": "lineal", "cooldown": 0.45, "capas": 12, "d": 768, "mlp": 2176, "kv": 0}[k]:
            continue
        shown.append(f"{k}={v}")
    return " ".join(shown)


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}".replace(".", ",")


def main():
    runs = sorted(RES.glob("ab6_*/"), key=lambda p: p.stat().st_mtime)
    rows = [load(r) for r in runs if r.is_dir()]
    control = next((r for r in rows if r["nombre"] == "ab6_control" and "bpb_ponderado" in r), None)
    ref = RES / "ab_tau0" / "resumen.json"
    ref = json.loads(ref.read_text()) if ref.exists() else None
    status = {}
    st = RES / "ab6_estado.tsv"
    if st.exists():
        for line in st.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                status[parts[0]] = parts[1:]
    print("# Ablaciones de R6 (600 pasos ≈ 15 M tokens, `--frac 0.03 --micro 5 --val-filas 1000`, RTX 4060)\n")
    print("BPB de la validación interna (filas finales del shard 3), media móvil de los pesos en el corte final. "
          "Δ en mBPB frente a `ab6_control` (negativo = mejor). Ruido de referencia: ~2–3 mBPB "
          "(compárese `ab6_control` con `ab6_control_s102` si se ejecutó).\n")
    print("| Variante | Flags | Estado | Ponderado | Δ mBPB | ES | CA | GL | EU | tok/s (entreno) | min | VRAM GB | Params | FLOPs contados |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    if ref:
        print(f"| ab_tau0 (R5, referencia) | | ok | {fmt(ref['bpb_ponderado'])} | "
              f"{fmt((ref['bpb_ponderado'] - control['bpb_ponderado']) * 1000, 1) if control else '—'} | "
              + " | ".join(fmt(ref[f'bpb_{l}']) for l in LANGS)
              + f" | {ref.get('tokens_por_s', '—')} | {round(ref['segundos'] / 60, 1)} | {ref.get('vram_max_gb', '—')} | "
              f"{ref['parametros'] / 1e6:.1f} M | {ref['flops'] / 1e17:.3f}e17 |")
    for r in rows:
        bpb = r.get("bpb_ponderado")
        delta = (bpb - control["bpb_ponderado"]) * 1000 if (bpb is not None and control) else None
        minutes = round(r["segundos"] / 60, 1) if "segundos" in r else "—"
        print(f"| {r['nombre']} | {flags(r.get('args'))} | {r['estado']} | {fmt(bpb)} | {fmt(delta, 1)} | "
              + " | ".join(fmt(r.get(f'bpb_{l}')) for l in LANGS)
              + f" | {r['tok_s_entreno'] or '—'} | {minutes} | {r.get('vram_max_gb', '—')} | "
              f"{r['parametros'] / 1e6:.1f} M | {r['flops'] / 1e17:.3f}e17 |" if "parametros" in r else
              f"| {r['nombre']} | | {r['estado']} | — | — | — | — | — | — | — | — | — | — | — |")
    missing = {k: v for k, v in status.items() if v[0] != "ok"}
    if missing:
        print("\n## Variantes que no terminaron bien\n")
        for k, v in missing.items():
            print(f"- `{k}`: {' · '.join(v)}. Log: `resultados/{k}.log`")
    print(f"\n_Generado por golfo/r6/resumir_ablaciones.py a partir de {len(rows)} carpetas._")


if __name__ == "__main__":
    sys.exit(main())
