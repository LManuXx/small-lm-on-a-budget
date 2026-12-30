#!/usr/bin/env python3
"""Cola de experimentos: barrido de lr de Muon al 5 % y comparación al 10 % con el mejor lr."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(nombre, *args):
    res = ROOT / "resultados" / nombre / "resumen.json"
    if not res.exists():
        subprocess.run([PY, str(ROOT / "golfo/train.py"), "--nombre", nombre, "--microbatch", "8", *args], check=True)
    return json.loads(res.read_text())


Q50 = ["--modelo", "qwen", "--d", "512", "--capas", "13", "--cabezas", "8", "--mlp", "1408"]
barrido = {lr: run(f"barrido_lr{lr}", *Q50, "--opt", "muon", "--lr", lr, "--frac", "0.05")["bpb_ponderado"]
           for lr in ("1.5e-3", "3e-3", "6e-3")}
print("barrido", barrido, flush=True)
lr = min(barrido, key=barrido.get)
if lr == "6e-3":  # el mejor está en el borde: probamos uno más
    barrido["1.2e-2"] = run("barrido_lr1.2e-2", *Q50, "--opt", "muon", "--lr", "1.2e-2", "--frac", "0.05")["bpb_ponderado"]
    lr = min(barrido, key=barrido.get)
if lr == "1.5e-3":
    barrido["7.5e-4"] = run("barrido_lr7.5e-4", *Q50, "--opt", "muon", "--lr", "7.5e-4", "--frac", "0.05")["bpb_ponderado"]
    lr = min(barrido, key=barrido.get)
print("mejor lr", lr, flush=True)

r = {}
r["R0 baseline oficial (AdamW 6e-4, coseno)"] = run("p10_base_adamw", "--modelo", "baseline", "--opt", "adamw", "--lr", "6e-4",
                                                    "--sched", "cosine", "--floor", "0.1", "--frac", "0.1")
r["R1 baseline + Muon WSD"] = run("p10_base_muon", "--modelo", "baseline", "--opt", "muon", "--lr", lr, "--frac", "0.1")
r["R2 Qwen 50M + Muon WSD"] = run("p10_q50_muon", *Q50, "--opt", "muon", "--lr", lr, "--frac", "0.1")
r["R3 Qwen 50M + Muon + pesos por lengua (tau 0,5)"] = run("p10_q50_muon_tau05", *Q50, "--opt", "muon", "--lr", lr,
                                                            "--tau", "0.5", "--frac", "0.1")
tabla = {k: {c: v[c] for c in ("parametros", "tokens", "bpb_es", "bpb_ca", "bpb_gl", "bpb_eu", "bpb_ponderado", "segundos")}
         for k, v in r.items()}
(ROOT / "resultados" / "comparacion_10pct.json").write_text(json.dumps({"barrido_lr": barrido, "lr": lr, "runs": tabla},
                                                                       indent=1, ensure_ascii=False) + "\n")
print(json.dumps(tabla, indent=1, ensure_ascii=False), flush=True)
