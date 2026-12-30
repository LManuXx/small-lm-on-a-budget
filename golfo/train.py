#!/usr/bin/env python3
"""Entrenamiento experimental del minigolfo en una sola GPU.

Ejemplos (desde parametro-mini-golfo/):
  python golfo/train.py --nombre base10 --modelo baseline --opt adamw --sched cosine --lr 6e-4 --frac 0.1
  python golfo/train.py --nombre q50_muon --modelo qwen --d 512 --capas 13 --cabezas 8 --mlp 1408 --opt muon --lr 3e-3

El presupuesto es una fracción de los FLOPs del baseline (6·N·D = 2,929e17) y los pasos salen de él.
Los datos se leen en el orden oficial; un modelo más pequeño consume más filas del prefijo.
Con --filas-por-sec 4 se empalman 4 filas seguidas del mismo flujo (contexto 4.000) sin cambiar los tokens por paso.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CTX, ROOT, bytes_per_token_table, evaluate, join_rows, lang_multipliers, load_train, load_val_long  # noqa: E402
from model import QwenLike, doc_block_mask, n_params  # noqa: E402
from muon import Muon  # noqa: E402

CORTES = (10, 25, 50, 75, 100)  # % del cómputo, como pide el leaderboard (ck_010 .. ck_100)

BUDGET = 292_897_989_328_896_000  # FLOPs 6ND del baseline oficial
VOCAB, BATCH = 16384, 128


def build_model(a):
    if a.modelo == "baseline":
        import importlib.util
        spec = importlib.util.spec_from_file_location("base_model", ROOT / "repo-oficial/baseline/model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        net = mod.GPT(VOCAB, layers=12, width=768, heads=12, mlp=3072, context=CTX)
        for blk in net.blocks:
            blk.qkv.weight.muon_split = 3
        net.uses_mask = False
        return net
    net = QwenLike(VOCAB, a.capas, a.d, a.cabezas, a.mlp, context=CTX * a.filas_por_sec, theta=a.theta)
    net.uses_mask = a.doc_mask
    return net


def lr_mult(step, total, a):
    warm = max(int(total * a.warmup), 1)
    if step < warm:
        return (step + 1) / warm
    if a.sched == "cosine":
        t = (step - warm) / max(total - warm - 1, 1)
        return a.floor + (1 - a.floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1)))
    start = int(total * (1 - a.cooldown))  # wsd: constante y bajada lineal al final
    if step < start:
        return 1.0
    return a.floor + (1 - a.floor) * (1 - (step - start) / max(total - start, 1))


def build_opt(net, a):
    emb = [p for n, p in net.named_parameters() if n in ("emb.weight", "embed_tokens.weight")]
    mats = [p for n, p in net.named_parameters() if p.dim() >= 2 and n not in ("emb.weight", "embed_tokens.weight")]
    vecs = [p for p in net.parameters() if p.dim() < 2]
    if a.opt == "adamw":
        groups = [{"params": emb + mats, "weight_decay": a.wd}, {"params": vecs, "weight_decay": 0.0}]
        return [torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, a.beta2), fused=True)]
    adam = torch.optim.AdamW([{"params": emb, "weight_decay": a.wd, "lr": a.lr * a.lr_emb},
                              {"params": vecs, "weight_decay": 0.0, "lr": a.lr * a.lr_emb}],
                             lr=a.lr, betas=(0.9, a.beta2), fused=True)
    muon = Muon(mats, lr=a.lr, momentum=a.momentum, weight_decay=a.wd)
    return [adam, muon]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--modelo", choices=["baseline", "qwen"], default="qwen")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--capas", type=int, default=13)
    ap.add_argument("--cabezas", type=int, default=8)
    ap.add_argument("--mlp", type=int, default=1408)
    ap.add_argument("--theta", type=float, default=10000.0)
    ap.add_argument("--doc-mask", action="store_true", help="entrenar sin atender a documentos anteriores")
    ap.add_argument("--filas-por-sec", type=int, default=1, choices=[1, 2, 4], help="contexto = filas · 1.000")
    ap.add_argument("--opt", choices=["adamw", "muon"], default="muon")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-emb", type=float, default=1.0, help="multiplicador del lr de AdamW con Muon")
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--momentum", type=float, default=0.95)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--sched", choices=["cosine", "wsd"], default="wsd")
    ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--cooldown", type=float, default=0.25)
    ap.add_argument("--floor", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.0, help="pesos por lengua: 0 = sin ponderar, 1 = pesos del BPB")
    ap.add_argument("--frac", type=float, default=0.1, help="fracción del presupuesto de FLOPs del minigolfo")
    ap.add_argument("--microbatch", type=int, default=16, help="secuencias por pasada (con 4 filas por sec., 2)")
    ap.add_argument("--val-filas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--reanudar", action="store_true", help="seguir desde resume.pt (último corte guardado)")
    a = ap.parse_args()

    out = ROOT / "resultados" / a.nombre
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.semilla)
    torch.set_float32_matmul_precision("high")
    net = build_model(a).cuda()
    params = n_params(net)
    k = a.filas_por_sec
    assert a.modelo == "qwen" or k == 1, "el baseline oficial solo tiene contexto 1.000"
    ctx, seqs = CTX * k, BATCH // k
    total = int(a.frac * BUDGET / (6 * params * BATCH * CTX))
    tokens, lang, wiki = load_train(total * BATCH + 64 * k)
    table = bytes_per_token_table()
    bpt = [table[tokens[:20000][lang[:20000] == i, 1:]].sum() / max((lang[:20000] == i).sum() * CTX, 1)
           for i in range(4)]
    mult = lang_multipliers(bpt, a.tau) if a.tau > 0 else np.ones(4)
    mult_t = torch.tensor(mult, dtype=torch.float32, device="cuda")
    tokens, lang, _ = join_rows(tokens, lang, wiki, 0, k)
    assert len(tokens) >= total * seqs, (len(tokens), total * seqs)
    val = load_val_long(a.val_filas, 4)
    info = {"args": vars(a), "parametros": params, "contexto": ctx, "pasos": total, "tokens": total * BATCH * CTX,
            "flops_6nd": 6 * params * total * BATCH * CTX, "bytes_por_token": [round(float(x), 3) for x in bpt],
            "multiplicadores": [round(float(x), 3) for x in mult]}
    print(json.dumps(info), flush=True)
    (out / "config.json").write_text(json.dumps(info, indent=1) + "\n")

    fwd = net if a.no_compile else torch.compile(net)
    mask_fn = doc_block_mask if net.uses_mask else None
    eval_mask = doc_block_mask if a.modelo == "qwen" else None  # el examen evalúa cada documento por separado
    opts = build_opt(net, a)
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    cuts = {round(total * p / 100): p for p in CORTES}
    first = 0
    if a.reanudar:
        st = torch.load(out / "resume.pt", map_location="cuda", weights_only=False)
        same = {k: v for k, v in st["args"].items() if k not in ("reanudar", "no_compile")}
        assert same == {k: v for k, v in vars(a).items() if k not in ("reanudar", "no_compile")}, \
            "los argumentos no coinciden con los del entrenamiento que se reanuda"
        net.load_state_dict(st["modelo"])
        for o, s in zip(opts, st["opts"]):
            o.load_state_dict(s)
        first = st["paso"]
        print(f"reanudando desde el paso {first} de {total}", flush=True)
    log = open(out / "log.jsonl", "a" if a.reanudar else "w")
    t0 = mark = time.time()
    window, nwin = torch.zeros((), device="cuda"), 0
    for step in range(first, total):
        m = lr_mult(step, total, a)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * m
        batch = torch.from_numpy(tokens[step * seqs : (step + 1) * seqs].astype(np.int64))
        blang = torch.from_numpy(lang[step * seqs : (step + 1) * seqs].astype(np.int64))
        for chunk, cl in zip(batch.split(a.microbatch), blang.split(a.microbatch)):
            chunk, cl = chunk.cuda(non_blocking=True), cl.cuda(non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fwd(x, mask_fn(x)) if mask_fn else fwd(x)
            loss_tok = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
            loss = (loss_tok.mean(1) * mult_t[cl]).sum() / seqs
            loss.backward()
            window += loss_tok.mean(1).sum().detach() / seqs
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        done, nwin = step + 1, nwin + 1
        if done % 25 == 0 or done in cuts:
            mean = window.item() / nwin
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            line = {"paso": done, "tokens": done * BATCH * CTX, "perdida": round(mean, 4), "lr_mult": round(m, 4),
                    "tokens_por_s": round(nwin * BATCH * CTX / (time.time() - mark))}
            if done in cuts:
                line.update(evaluate(fwd, val, table, ctx, mask_fn=eval_mask))
                line["corte"] = f"ck_{cuts[done]:03d}"
                torch.save(net.state_dict(), out / "modelo.pt")
                if a.modelo == "qwen":  # carpeta Hugging Face lista para evaluar_ejecucion.py
                    from export import to_hf
                    to_hf(net, ctx, out / line["corte"])
                torch.save({"args": vars(a), "paso": done, "modelo": net.state_dict(),
                            "opts": [o.state_dict() for o in opts]}, out / "resume.tmp")
                (out / "resume.tmp").replace(out / "resume.pt")
            print(json.dumps(line), file=log, flush=True)
            print(line, flush=True)
            window, nwin, mark = torch.zeros((), device="cuda"), 0, time.time()
    resumen = {**info, **line, "segundos": round(time.time() - t0),
               "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / "resumen.json").write_text(json.dumps(resumen, indent=1) + "\n")
    print(resumen, flush=True)


if __name__ == "__main__":
    main()
