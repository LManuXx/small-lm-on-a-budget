#!/usr/bin/env python3
"""Entrena R6 con las 500.000 primeras filas del minigolfo, una vez y en orden, con contexto 1.000.

  python golfo/r6/train_r6.py --nombre r6_s101 --piezas 1,2,3,4      # receta con piezas
  python golfo/r6/train_r6.py --nombre prueba --frac 0.002 --micro 5  # sin piezas = R5 (+ corte de copia en <eos>)

Sin flags es la receta R5 (con la clave de copia cortada en <eos>; `--copia-como-r5` la deja bit a bit como R5).
Cada pieza de ideas_mejora.md §2 tiene sus flags y `--piezas` las activa por grupos:
  1 --ngram                           rama de continuación exacta 1..4 dentro del documento
  2 --normuon --lote 32               NorMuon V4 (QKV dividido, v^-0,25, momento adaptativo, cautious WD)
  3 --forma                           16 capas × 640, GQA-5 (10 Q / 5 KV), FFN que llena el presupuesto
  4 --pares-dobles --trigramas 32768  pares 65.521 / 65.519 × 32 sin colisiones y tabla de trigramas
  5 --copia-null --copia-cabezas 2    copia con columna nula y 2 cabezas
  6 --conv 4 --vres --unet --lag2     convolución causal corta, value residual, saltos U-Net y lag2
  7 --act xielu --z-loss 1e-4 --calib xIELU, z-loss y calibración de logits
  8 --bajada sqrt --cooldown 0.25     plan 1-sqrt WSD
Extra (no en --piezas): --ple 48 inyecta la memoria léxica en cada capa y --canon indexa pares y trigramas con
ids canónicos (N-gram PLE de Jamarlli, #98).
Un flag escrito explícitamente manda sobre lo que pone --piezas.

Guarda en resultados/NOMBRE/ los cortes ck_010 … ck_100 (carpetas de transformers con la media móvil de los
pesos, el tokenizador oficial y modeling_r6.py), resume.pt en cada corte, log.jsonl y resumen.json.

NorMuon V4 sigue a Tramontana/Pícaro (ArthurOstapenko, #81/#82, experimentos/picaro/optim_frontier.py,
Apache-2.0), que lo toma de NorMuon V4 (maarcoscuesta18, #67). Reimplementado aquí.
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from data import CTX, EOS, REVISION, ROOT, TOKENIZER, bytes_per_token_table, evaluate, lang_multipliers, load_train, load_val_long  # noqa: E402
from modeling_r6 import NGRAM_ORDERS, R6Config, R6LM, doc_ids  # noqa: E402

PRESUPUESTO, FILAS = 3 * 10**17, 500_000
OBJETIVO_AUTO = 2.99e17  # el FFN automático llena hasta aquí (deja 1e15 de margen)
CORTES = (10, 25, 50, 75, 100)
NS = 5  # iteraciones de Newton-Schulz
PIEZAS = {
    1: dict(ngram=True),
    2: dict(normuon=True, lote=32),
    3: dict(forma=True),
    4: dict(pares_dobles=True, trigramas=32768),
    5: dict(copia_null=True, copia_cabezas=2),
    6: dict(conv=4, vres=True, unet=True, lag2=True),
    7: dict(act="xielu", z_loss=1e-4, calib=True),
    8: dict(bajada="sqrt", cooldown=0.25),
}


def ns_cost(m, n, iters=NS):
    """X·Xᵀ, su cuadrado y el producto por X en cada iteración de Newton-Schulz."""
    a, b = sorted((m, n))
    return 2 * iters * a * a * (2 * b + a)


def muon_groups(net, normuon):
    """Matrices de los bloques que van a Muon, agrupadas por forma (y papel con NorMuon)."""
    groups = {}
    for name, p in net.named_parameters():
        if p.ndim == 2 and name.startswith("layers.") and ".conv_" not in name:
            role = ("qkv" if name.endswith("qkv.weight") else "up" if name.endswith("up.weight") else "std") if normuon else ""
            groups.setdefault((*p.shape, role), []).append(p)
    return groups


def muon_flops(groups, cfg, normuon):
    """Newton-Schulz por paso. Con NorMuon, QKV se ortogonaliza en 4 trozos: Q en dos mitades, K y V."""
    d, kvd, total = cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, 0
    for (m, n, role), ps in groups.items():
        if normuon and role == "qkv":
            total += len(ps) * (2 * ns_cost(d // 2, n) + 2 * ns_cost(kvd, n))
        else:
            total += len(ps) * ns_cost(m, n)
    return total


class Optim:
    """Muon (o NorMuon V4) agrupado para las matrices de los bloques; AdamW para el resto."""

    def __init__(self, net, a, total):
        self.a, self.total, self.cfg = a, total, net.config
        self.groups = muon_groups(net, a.normuon)
        muon_ids = {id(p) for ps in self.groups.values() for p in ps}
        adam = {}
        for name, p in net.named_parameters():
            if id(p) in muon_ids:
                continue
            if name == "tokens.weight":
                lr, wd = a.lr_emb, 0.1
            elif name in ("pairs.weight", "pairs_a.weight", "pairs_b.weight", "trigrams.weight"):
                lr, wd = a.lr_pares, 0.08
            elif p.ndim == 2 and ".conv_" not in name:
                lr, wd = a.lr_cabeza, 0.1
            else:
                lr, wd = a.lr_escalas, 0.0
            adam.setdefault((lr, wd), []).append(p)
        self.adam = torch.optim.AdamW([dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()],
                                      betas=(0.9, 0.96 ** (a.lote / 100)), fused=True)
        self.n_muon = sum(p.numel() for ps in self.groups.values() for p in ps)
        self.n_adam = sum(p.numel() for g in adam.values() for p in g)
        self.buffers = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups.items()]
        # Segundo momento de NorMuon: por columnas en la proyección de subida del FFN y por filas en el resto.
        self.second = [ps[0].new_zeros(len(ps), 1, n) if role == "up" else ps[0].new_zeros(len(ps), m, 1)
                       for (m, n, role), ps in self.groups.items()] if a.normuon else []
        # El calentamiento y la rampa de momento se escalan con el número de pasos (20.000 en la receta).
        self.warm = max(1, round(30 * total / 20000))
        self.ramp = max(1, round(1000 * total / 20000))

    def flops_per_step(self):
        return muon_flops(self.groups, self.cfg, self.a.normuon)

    def elementwise_per_step(self):
        """Operaciones elemento a elemento del optimizador: AdamW ~12 por parámetro, Muon ~10 y NorMuon ~30."""
        return 12 * self.n_adam + (30 if self.a.normuon else 10) * self.n_muon

    def scale(self, i):
        a = self.a
        if a.bajada == "lineal":
            decay = a.floor + (1 - a.floor) * (1 - i / max(self.total - 1, 1)) / a.cooldown
        else:  # 1-sqrt en la fracción final
            prog = min(1.0, max(0.0, (i / max(self.total - 1, 1) - 1 + a.cooldown) / a.cooldown))
            decay = a.floor + (1 - a.floor) * (1 - math.sqrt(prog))
        return min((i + 1) / self.warm, 1.0, decay)

    @staticmethod
    def ortho(x, polish=False):
        m, n = x.shape[-2:]
        x = (x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)).bfloat16()
        if m > n:
            x = x.mT
        for k in range(NS):
            a_, b_, c_ = (1.875, -1.25, 0.375) if polish and k == NS - 1 else (3.4445, -4.775, 2.0315)
            aa = x @ x.mT
            b = torch.baddbmm(aa, aa, aa, beta=b_, alpha=c_)
            x = torch.baddbmm(x, b, x, beta=a_)
        return (x.mT if m > n else x).float()

    @torch.no_grad()
    def step(self, i):
        s = self.scale(i)
        for g in self.adam.param_groups:
            g["lr"] = g["peak"] * s
        self.adam.step()
        beta, lr = min(0.95, 0.85 + 0.1 * i / self.ramp), self.a.lr * s
        if self.a.normuon:
            self.normuon_step(beta, lr)
            return lr
        for buf, ((m, n, _), ps) in zip(self.buffers, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1 - beta)
            grad.lerp_(buf, beta)  # Nesterov
            x = (grad / (grad.norm(dim=(-2, -1), keepdim=True) + 1e-7)).bfloat16()
            if m > n:
                x = x.mT
            for _ in range(NS):
                aa = x @ x.mT
                b = torch.baddbmm(aa, aa, aa, beta=-4.775, alpha=2.0315)
                x = torch.baddbmm(x, b, x, beta=3.4445)
            update = (x.mT if m > n else x).float()
            torch._foreach_mul_(ps, 1 - self.a.wd_muon * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-lr * max(1.0, (m / n) ** 0.5))
        return lr

    def normuon_step(self, beta, lr):
        d, kvd = self.cfg.hidden_size, self.cfg.num_key_value_heads * self.cfg.head_dim
        for buf, v2, ((m, n, role), ps) in zip(self.buffers, self.second, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            # Momento adaptativo: baja si el gradiente se opone a la historia.
            cos = (grad * buf).sum((-2, -1), keepdim=True) / (
                grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
            mom = (beta + 0.05 * cos.clamp(-1.0, 0.0)).clamp_min(0.0)
            buf.lerp_(grad, 1 - mom)
            upd = grad.lerp(buf, mom)  # Nesterov
            if role == "qkv":
                q, k, v = upd.split([d, kvd, kvd], -2)
                update = torch.cat([self.ortho(u, True) for u in (*q.chunk(2, -2), k, v)], -2)
            else:
                update = self.ortho(upd, True)
            step = lr * max(1.0, (m / n) ** 0.5)
            # Normalización por el segundo momento del gradiente (v^-0,25) conservando la norma, con tope de
            # confianza: la actualización no mueve más del 2 % de la norma de la matriz.
            stat = grad.square().mean(-2 if role == "up" else -1, keepdim=True)
            v2.lerp_(stat, 0.05)
            floor = stat.mean((-2, -1), keepdim=True) * 1e-4
            w = torch.stack([p.detach() for p in ps])
            target = update.norm(dim=(-2, -1), keepdim=True).minimum(w.norm(dim=(-2, -1), keepdim=True) * (0.02 / step))
            update = update / v2.maximum(floor).clamp_min(1e-30).pow(0.25)
            update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
            # Cautious weight decay: solo donde la actualización ya empuja hacia cero.
            torch._foreach_add_(ps, (w * ((update * w) > 0)).unbind(), alpha=-self.a.wd_muon * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-step)

    def state_dict(self):
        return {"adam": self.adam.state_dict(), "muon": self.buffers, "second": self.second}

    def load_state_dict(self, st):
        self.adam.load_state_dict(st["adam"])
        for dst, src in zip(self.buffers + self.second, st["muon"] + st.get("second", []), strict=True):
            dst.copy_(src)


def lookup_params(net):
    """Tablas que se indexan (no se multiplican)."""
    return sum(getattr(net, n).weight.numel() for n in ("tokens", "pairs", "pairs_a", "pairs_b", "trigrams") if hasattr(net, n))


def budget(net, a, tokens, steps, c):
    """FLOPs contando operaciones (como #48 y #27) y, por separado, 6·N·D con todos los parámetros.

    - modelo: 6 por parámetro no indexado y token (incluye GQA, convoluciones, puertas y proyecciones).
    - atención: QK y AV causales de las cabezas de consulta (con GQA el coste es el de las 10 cabezas de Q) y
      QK de la copia por cabeza de copia.
    - n-grama: ~24 operaciones por par (i, j) de la ventana (comparaciones, órdenes, normalización y acierto),
      sin pasada hacia atrás porque no tiene parámetros. Se cuentan las t² parejas, no solo las causales.
    - activación (xIELU, ~10 por elemento ×3) y calibración de logits (~6 por logit ×3).
    - optimizador: Newton-Schulz (con QKV dividido en NorMuon) y operaciones elemento a elemento.
    - EMA (3 por parámetro y paso) e índices (16 por token y tabla).
    """
    n = sum(p.numel() for p in net.parameters())
    groups = muon_groups(net, a.normuon)
    n_muon = sum(p.numel() for ps in groups.values() for p in ps)
    attn = (CTX + 1) * c.num_attention_heads * c.head_dim * c.num_hidden_layers + CTX * c.pointer * c.copy_heads
    tables = 1 + int(bool(c.pairs) or c.dual_pairs) + int(c.dual_pairs) + int(bool(c.trigrams))
    parts = {"modelo": 6 * (n - lookup_params(net)) * tokens, "atencion": 6 * attn * tokens,
             "ngram": (24 * CTX * tokens) if c.ngram else 0,
             "activacion": (30 * c.intermediate_size * c.num_hidden_layers * tokens) if c.act == "xielu" else 0,
             "calibracion": (18 * c.vocab_size * tokens) if c.logit_calib else 0,
             "optimizador": muon_flops(groups, c, a.normuon) * steps,
             "optimizador_elementos": (12 * (n - n_muon) + (30 if a.normuon else 10) * n_muon) * steps,
             "ema": 3 * n * steps, "indices": 16 * tables * tokens}
    return {"parametros": n, "activos": n, "tokens": tokens, "flops_6nd": 6 * n * tokens,
            "flops": sum(parts.values()), "desglose": parts}


def make_config(a, mlp):
    return R6Config(hidden_size=a.d, num_hidden_layers=a.capas, intermediate_size=mlp, num_key_value_heads=a.kv or None,
                    pairs=a.pares, pointer=a.puntero, xsa=not a.sin_xsa, gated=not a.sin_puerta,
                    doc_mask=not a.sin_doc_mask, copy_eos_cut=not a.copia_como_r5, copy_heads=a.copia_cabezas,
                    copy_null=a.copia_null, dual_pairs=a.pares_dobles, trigrams=a.trigramas, trigram_dim=a.trigram_dim,
                    ngram=a.ngram, conv=a.conv, value_residual=a.vres, unet=a.unet, lag2=a.lag2, act=a.act,
                    z_loss=a.z_loss, logit_calib=a.calib, ple=a.ple, canon=a.canon, max_position_embeddings=CTX)


def plan_budget(a, mlp):
    """Presupuesto de la receta completa (FILAS filas) sin reservar memoria: modelo en el dispositivo meta."""
    cfg = make_config(a, mlp)
    with torch.device("meta"):
        net = R6LM(cfg)
    full = FILAS // a.lote
    return budget(net, a, full * a.lote * CTX, full, cfg)


def fits(info):
    return max(info["flops"], info["flops_6nd"])


def auto_mlp(a):
    """El mayor FFN (múltiplo de 64) cuyo presupuesto no pasa de OBJETIVO_AUTO."""
    lo, hi = 1, 128  # en unidades de 64
    while fits(plan_budget(a, hi * 64)) <= OBJETIVO_AUTO:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fits(plan_budget(a, mid * 64)) <= OBJETIVO_AUTO else (lo, mid)
    return lo * 64


def canon_table(vocab_size=16384):
    """Id canónico de cada token: agrupa variantes de mayúsculas, NFKC y espacio/salto inicial (como #98)."""
    import unicodedata
    vocab = json.loads(Path(TOKENIZER).read_text(encoding="utf-8"))["model"]["vocab"]
    id_to_tok = {i: t for t, i in vocab.items()}
    table, seen = list(range(vocab_size)), {}
    for i in range(2, vocab_size):  # 0 = <bos>, 1 = <eos> no cambian
        raw = id_to_tok.get(i, "")
        key = unicodedata.normalize("NFKC", raw.replace("Ġ", " ").replace("Ċ", "\n")).strip().lower() or f"\0{raw}"
        table[i] = seen.setdefault(key, len(seen) + 2)
    return table


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--piezas", default="", help="grupos de ideas_mejora.md §2 que se activan, p. ej. 1,2,4")
    ap.add_argument("--frac", type=float, default=1.0, help="fracción de los pasos (pruebas); 1 = receta completa")
    ap.add_argument("--lote", type=int, default=25, help="filas por paso")
    ap.add_argument("--micro", type=int, default=25, help="filas por pasada (si no divide al lote, la última es menor)")
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--capas", type=int, default=12)
    ap.add_argument("--kv", type=int, default=0, help="cabezas de clave/valor (0 = tantas como de consulta)")
    ap.add_argument("--mlp", type=int, default=2176, help="ancho del FFN (0 = el mayor que cabe en el presupuesto)")
    ap.add_argument("--forma", action="store_true", help="pieza 3: 16 capas × 640, GQA-5 y FFN automático")
    ap.add_argument("--pares", type=int, default=65536, help="filas de la tabla de pares (0 = sin pares)")
    ap.add_argument("--pares-dobles", action="store_true", help="pieza 4: pares 65.521/65.519 × 32 sin colisiones")
    ap.add_argument("--trigramas", type=int, default=0, help="filas de la tabla de trigramas (0 = sin ella)")
    ap.add_argument("--trigram-dim", type=int, default=32)
    ap.add_argument("--puntero", type=int, default=64, help="dimensión de la copia (0 = sin copia)")
    ap.add_argument("--copia-cabezas", type=int, default=1)
    ap.add_argument("--copia-null", action="store_true", help="columna nula en la copia")
    ap.add_argument("--copia-como-r5", action="store_true", help="clave de copia del <eos> sin cortar (R5 exacto)")
    ap.add_argument("--ngram", action="store_true", help="pieza 1: rama de continuación n-grama 1..4")
    ap.add_argument("--conv", type=int, default=0, help="núcleo de la convolución causal (0 = sin ella)")
    ap.add_argument("--vres", action="store_true", help="value residual")
    ap.add_argument("--unet", action="store_true", help="saltos U-Net")
    ap.add_argument("--lag2", action="store_true")
    ap.add_argument("--act", choices=("relu2", "xielu"), default="relu2")
    ap.add_argument("--z-loss", type=float, default=0.0)
    ap.add_argument("--calib", action="store_true", help="calibración afín de los logits")
    ap.add_argument("--ple", type=int, default=0, help="N-gram PLE: memoria léxica en cada capa (0 = no)")
    ap.add_argument("--canon", action="store_true", help="pares y trigramas sobre ids canónicos")
    ap.add_argument("--normuon", action="store_true", help="pieza 2: NorMuon V4 en lugar de Muon")
    ap.add_argument("--sin-doc-mask", action="store_true", help="el tronco atiende a documentos anteriores")
    ap.add_argument("--sin-xsa", action="store_true")
    ap.add_argument("--sin-puerta", action="store_true")
    ap.add_argument("--tau", type=float, default=0.0, help="pesos por lengua: 0 = sin ponderar (receta)")
    ap.add_argument("--lr", type=float, default=0.010, help="lr de Muon")
    ap.add_argument("--lr-emb", type=float, default=0.007)
    ap.add_argument("--lr-cabeza", type=float, default=0.0014)
    ap.add_argument("--lr-pares", type=float, default=0.006)
    ap.add_argument("--lr-escalas", type=float, default=0.008)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--bajada", choices=("lineal", "sqrt"), default="lineal")
    ap.add_argument("--cooldown", type=float, default=0.45, help="fracción final con bajada")
    ap.add_argument("--floor", type=float, default=0.03)
    ap.add_argument("--ema", type=float, default=0.005, help="peso mínimo del paso nuevo en la media (0 = sin media)")
    ap.add_argument("--val-filas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--sin-compilar", action="store_true")
    ap.add_argument("--reanudar", action="store_true", help="seguir desde resume.pt (último corte guardado)")
    ap.add_argument("--solo-presupuesto", action="store_true", help="imprime el presupuesto y sale")
    first = ap.parse_known_args(argv)[0]
    for k in (int(x) for x in first.piezas.split(",") if x.strip()):
        ap.set_defaults(**PIEZAS[k])  # los flags escritos explícitamente mandan
    a = ap.parse_args(argv)
    if a.forma:
        ap.set_defaults(capas=16, d=640, kv=5, mlp=0)
        a = ap.parse_args(argv)
    if a.mlp == 0:
        a.mlp = auto_mlp(a)
    return a


def main():
    a = parse_args()
    if a.solo_presupuesto:
        info = plan_budget(a, a.mlp)
        print(json.dumps({"mlp": a.mlp, **info}, indent=1))
        print(f"6ND {info['flops_6nd']:.4e}  contado {info['flops']:.4e}  "
              f"{'cabe' if fits(info) <= PRESUPUESTO else 'NO CABE'}")
        return
    out = ROOT / "resultados" / a.nombre
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.semilla)
    torch.set_float32_matmul_precision("high")
    cfg = make_config(a, a.mlp)
    net = R6LM(cfg).cuda().train()
    if cfg.canon:
        net.canon_table.copy_(torch.tensor(canon_table(cfg.vocab_size), dtype=torch.float32))

    full = FILAS // a.lote
    total = max(1, int(full * a.frac))
    tokens_total = total * a.lote * CTX
    rows, lang, _ = load_train(total * a.lote)
    assert len(rows) == total * a.lote <= FILAS
    opt = Optim(net, a, total)
    info = budget(net, a, full * a.lote * CTX, full, cfg)
    if max(info["flops"], info["flops_6nd"]) > PRESUPUESTO:
        raise SystemExit(f"fuera del presupuesto: {info}")

    table = bytes_per_token_table()
    bpt = [table[rows[:20000][lang[:20000] == i, 1:]].sum() / max((lang[:20000] == i).sum() * CTX, 1)
           for i in range(4)]
    mult = lang_multipliers(bpt, a.tau) if a.tau > 0 else np.ones(4)
    mult_t = torch.tensor(mult, dtype=torch.float32, device="cuda")
    val = load_val_long(a.val_filas, 4)
    receta = {"args": vars(a), **info, "pasos": total, "tokens_ejecutados": tokens_total, "contexto": CTX,
              "filas": total * a.lote, "semilla": a.semilla, "revision": REVISION,
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "bytes_por_token": [round(float(x), 3) for x in bpt], "multiplicadores": [round(float(x), 3) for x in mult],
              "codigo": {f.name: digest(f) for f in (HERE / "train_r6.py", HERE / "modeling_r6.py", HERE.parent / "data.py")}}
    print(json.dumps(receta), flush=True)
    (out / "receta.json").write_text(json.dumps(receta, indent=1) + "\n")

    if cfg.doc_mask:
        from torch.nn.attention.flex_attention import create_block_mask

        def make_mask(x):
            doc = doc_ids(x, EOS)
            return create_block_mask(lambda b, h, q, kv: (q >= kv) & (doc[b, q] == doc[b, kv]),
                                     x.size(0), None, x.size(1), x.size(1), device=x.device)
    else:
        def make_mask(x):
            return None
    obj = net.objective if a.sin_compilar else torch.compile(net.objective)

    ema = {k: v.detach().clone() for k, v in net.state_dict().items()} if a.ema else None
    params = list(net.state_dict().values())
    evalnet = R6LM(cfg).cuda().eval()

    def evaluate_ema():
        evalnet.load_state_dict(ema if ema is not None else net.state_dict())
        return evaluate(lambda x: evalnet(x).logits, val, table, CTX, micro_tokens=8000)

    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                  clean_up_tokenization_spaces=False)

    cuts = {total * p // 100: p for p in CORTES}
    first, elapsed = 0, 0.0
    if a.reanudar:
        st = torch.load(out / "resume.pt", map_location="cuda", weights_only=False)
        same = lambda d: {k: v for k, v in d.items() if k not in ("reanudar", "sin_compilar", "micro")}
        assert same(st["args"]) == same(vars(a)), "los argumentos no coinciden con los del entrenamiento que se reanuda"
        net.load_state_dict(st["modelo"])
        if ema is not None:
            ema = st["ema"]
        opt.load_state_dict(st["opt"])
        first, elapsed = st["paso"], st["segundos"]
        print(f"reanudando desde el paso {first} de {total}", flush=True)
    log = open(out / "log.jsonl", "a" if a.reanudar else "w")
    t0 = time.time() - elapsed
    mark, window, nwin = time.time(), torch.zeros((), device="cuda"), 0
    for i in range(first, total):
        step = i + 1
        batch = torch.from_numpy(rows[i * a.lote : step * a.lote].astype(np.int64))
        blang = torch.from_numpy(lang[i * a.lote : step * a.lote].astype(np.int64))
        for chunk, cl in zip(batch.split(a.micro), blang.split(a.micro)):
            chunk, cl = chunk.cuda(non_blocking=True), cl.cuda(non_blocking=True)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                per_tok, zl = obj(x, y, make_mask(x))
            row = per_tok.mean(1)
            loss = (row * mult_t[cl]).sum() / a.lote
            if zl is not None:
                loss = loss + cfg.z_loss * zl.sum() / a.lote
            loss.backward()
            window += row.sum().detach() / a.lote
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        lr = opt.step(i)
        net.zero_grad(set_to_none=True)
        if ema is not None:
            torch._foreach_lerp_(list(ema.values()), params, max(1 / step, a.ema))
        nwin += 1
        if step % 25 == 0 or step in cuts or step <= 3:
            mean = window.item() / nwin
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {step}")
            line = {"paso": step, "tokens": step * a.lote * CTX, "perdida": round(mean, 4), "grad": round(grad.item(), 3),
                    "lr": round(lr, 5), "tokens_por_s": round(nwin * a.lote * CTX / (time.time() - mark))}
            if step in cuts:
                name = f"ck_{cuts[step]:03d}"
                line.update(evaluate_ema())
                line["corte"] = name
                tmp = out / (name + ".tmp")
                evalnet.save_pretrained(tmp)  # ya tiene cargada la media móvil
                tok.save_pretrained(tmp)
                shutil.copy(TOKENIZER, tmp / "tokenizer.json")  # el oficial, byte a byte
                if (out / name).exists():
                    shutil.rmtree(out / name)
                tmp.rename(out / name)
                torch.save({"args": vars(a), "paso": step, "segundos": time.time() - t0, "modelo": net.state_dict(),
                            "ema": ema, "opt": opt.state_dict()}, out / "resume.tmp")
                (out / "resume.tmp").replace(out / "resume.pt")
            line["segundos"] = round(time.time() - t0)
            print(json.dumps(line), file=log, flush=True)
            print(line, flush=True)
            window, nwin, mark = torch.zeros((), device="cuda"), 0, time.time()
    secs = time.time() - t0
    resumen = {**receta, **line, "segundos": round(secs), "horas_gpu": round(secs / 3600, 3),
               "tokens_por_s": round(tokens_total / secs),
               "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / "resumen.json").write_text(json.dumps(resumen, indent=1) + "\n")
    print(resumen, flush=True)


if __name__ == "__main__":
    main()
