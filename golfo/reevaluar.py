#!/usr/bin/env python3
"""Vuelve a medir un modelo ya entrenado con la validación de contexto largo (la misma que usa train.py ahora).

  python golfo/reevaluar.py resultados/NOMBRE [--sin-mascara]

Escribe resultados/NOMBRE/reevaluacion.json. Sirve para comparar modelos antiguos (contexto 1.000) con los nuevos.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CTX, bytes_per_token_table, evaluate, load_val_long  # noqa: E402
from model import QwenLike, doc_block_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--sin-mascara", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((a.carpeta / "config.json").read_text())
    arg = cfg["args"]
    assert arg["modelo"] == "qwen", "solo modelos QwenLike"
    ctx = cfg.get("contexto", CTX)
    torch.set_float32_matmul_precision("high")
    net = QwenLike(16384, arg["capas"], arg["d"], arg["cabezas"], arg["mlp"], context=ctx, theta=arg["theta"]).cuda()
    net.load_state_dict(torch.load(a.carpeta / "modelo.pt", map_location="cuda"))
    out = evaluate(torch.compile(net), load_val_long(arg["val_filas"], 4), bytes_per_token_table(), ctx,
                   mask_fn=None if a.sin_mascara else doc_block_mask)
    out = {"contexto": ctx, "mascara_documento": not a.sin_mascara, **out}
    (a.carpeta / "reevaluacion.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
