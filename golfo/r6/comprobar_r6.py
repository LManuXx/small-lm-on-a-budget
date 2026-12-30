#!/usr/bin/env python3
"""Comprobaciones de R6 en GPU, con modelos pequeños y en float32.

  python golfo/r6/comprobar_r6.py                 # todas las configuraciones
  python golfo/r6/comprobar_r6.py --colisiones    # además, pares dobles sin colisiones en los 16.384² bigramas
  python golfo/r6/comprobar_r6.py --flops         # además, FlopCounterMode frente a budget() a tamaño real

Para cada configuración (R6 sin flags, cada pieza sola y todas juntas):
- causalidad: cambiar el token p no altera ninguna salida en posiciones < p;
- documentos: cambiar tokens de un documento no altera las salidas de los documentos siguientes;
- las probabilidades de la mezcla suman 1;
- la pérdida de entrenamiento (flex_attention + BlockMask) y las log-probabilidades de transformers
  (máscara booleana) coinciden;
- la rama n-grama coincide con una implementación por fuerza bruta.
"""
import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from modeling_r6 import R6Config, R6LM, doc_ids, ngram_continuation, same_doc_causal  # noqa: E402

EOS = 1
NOISE = 1e-5  # los kernels de GPU no son deterministas: la misma entrada varía ~5e-7
SMALL = dict(vocab_size=512, hidden_size=128, num_hidden_layers=4, head_dim=32, intermediate_size=256,
             pairs=4096, pair_dim=16, pointer=16, max_position_embeddings=256)
CONFIGS = {
    "r6_sin_flags": {},
    "r5_exacto": dict(copy_eos_cut=False),
    "p1_ngram": dict(ngram=True),
    "p3_gqa": dict(num_key_value_heads=2),
    "p4_pares": dict(dual_pairs=True, dual_p1=4093, dual_p2=4091, trigrams=2048, trigram_dim=16),
    "p5_copia": dict(copy_null=True, copy_heads=2),
    "p6_bloque": dict(conv=4, value_residual=True, unet=True, lag2=True),
    "p7_salida": dict(act="xielu", z_loss=1e-4, logit_calib=True),
    "p4b_ple_canon": dict(dual_pairs=True, dual_p1=4093, dual_p2=4091, trigrams=2048, trigram_dim=16, ple=8,
                          canon=True),
    "todas": dict(ngram=True, num_key_value_heads=2, dual_pairs=True, dual_p1=4093, dual_p2=4091, trigrams=2048,
                  trigram_dim=16, copy_null=True, copy_heads=2, conv=4, value_residual=True, unet=True, lag2=True,
                  act="xielu", z_loss=1e-4, logit_calib=True),
}


def random_ids(b, t, vocab, gen, repeat=True):
    """Secuencias con varios <eos> y fragmentos repetidos (para que la copia y los n-gramas casen)."""
    ids = torch.randint(2, 40 if repeat else vocab, (b, t), generator=gen)
    for r in range(b):
        for p in torch.randint(1, t, (4,), generator=gen).tolist():
            ids[r, p] = EOS
    return ids


def ngram_brute(ids, weights):
    b, t = ids.shape
    doc = doc_ids(ids, EOS)
    w = torch.zeros(b, t, t)
    for r in range(b):
        for i in range(t):
            for j in range(i):
                if doc[r, j] != doc[r, i]:
                    continue
                prev = 0.0
                for k in range(len(weights)):
                    if j - k < 0 or doc[r, j - k] != doc[r, i] or ids[r, i - k] != ids[r, j - k]:
                        break
                    w[r, i, j] += weights[k] - prev
                    prev = weights[k]
    tot = w.sum(-1, keepdim=True)
    return torch.where(tot > 0, w / tot.clamp_min(1e-30), w)


def check_ngram(gen):
    ids = random_ids(3, 120, 512, gen)
    ids[:, 50:60] = ids[:, 20:30]  # repeticiones largas
    ref = ngram_brute(ids, (1.0, 8.0, 64.0, 512.0))
    got, nxt, has = ngram_continuation(ids, doc_ids(ids, EOS), (1.0, 8.0, 64.0, 512.0))
    assert torch.allclose(got, ref, atol=1e-6), (got - ref).abs().max()
    assert torch.equal(has, ref.sum(-1) > 0)
    assert torch.equal(nxt[:, :-1], ids[:, 1:])
    # La continuación de la fila i solo usa j < i, luego ids[j + 1] con j + 1 <= i.
    assert not got.triu().any()
    print(f"n-grama = fuerza bruta (máx. orden 4 en {int((ref > 0).sum())} pares)")


def logprobs_hf(net, ids):
    return net(ids).logits


@torch.no_grad()
def check_config(name, extra, gen):
    from torch.nn.attention.flex_attention import create_block_mask
    torch.manual_seed(0)
    net = R6LM(R6Config(**SMALL, **extra)).cuda().eval()
    if extra.get("canon"):  # tabla canónica de prueba: agrupa ids, deja <bos> y <eos>
        tab = torch.arange(SMALL["vocab_size"], dtype=torch.float32)
        tab[2:] = (tab[2:] - 2) % 17 + 2
        net.canon_table.copy_(tab)
    # Pesos no triviales en las puertas y escalas que empiezan a cero.
    for n, p in net.named_parameters():
        if any(k in n for k in ("gate", "router", "lag", "unet", "calib", "mix", "conv_", "vres")):
            p.add_(torch.randn_like(p) * 0.3)
    b, t = 3, 200
    ids = random_ids(b, t, SMALL["vocab_size"], gen).cuda()
    lp = logprobs_hf(net, ids)
    total = lp.logsumexp(-1)
    sum_err = (total).abs().max().item()
    assert sum_err < 1e-4, sum_err

    # Pérdida de entrenamiento con flex_attention frente a transformers.
    doc = doc_ids(ids, EOS)
    bm = create_block_mask(lambda bb, h, q, kv: (q >= kv) & (doc[bb, q] == doc[bb, kv]), b, None, t, t, device="cuda")
    x, y = ids[:, :-1], ids[:, 1:]
    docx = doc_ids(x, EOS)
    bmx = create_block_mask(lambda bb, h, q, kv: (q >= kv) & (docx[bb, q] == docx[bb, kv]), b, None, t - 1, t - 1,
                            device="cuda")
    nll, zl = net.objective(x, y, bmx)
    ref = -net(x).logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    diff = (nll - ref).abs().max().item()
    assert diff < 1e-4, diff
    if extra.get("z_loss"):
        assert zl is not None and torch.isfinite(zl).all()
    del bm

    # Causalidad: cambiar el token p no cambia nada en < p.
    worst = 0.0
    for p in (5, 77, 150, 199):
        ids2 = ids.clone()
        ids2[:, p] = (ids2[:, p] + 7) % SMALL["vocab_size"]
        ids2[:, p] = torch.where(ids2[:, p] == EOS, 3, ids2[:, p])
        ids2[:, p] = torch.where(ids[:, p] == EOS, EOS, ids2[:, p])  # no mueve los límites de documento
        lp2 = logprobs_hf(net, ids2)
        worst = max(worst, (lp2[:, :p] - lp[:, :p]).abs().max().item())
    assert worst < NOISE, f"{name}: fuga de futuro {worst}"

    # Documentos: cambiar lo anterior al último <eos> no cambia el documento que abre.
    leak = 0.0
    for r in range(b):
        last = int((ids[r] == EOS).nonzero().max())
        if last < 2:
            continue
        ids3 = ids.clone()
        before = ids3[r, :last]
        ids3[r, :last] = torch.where(before == EOS, EOS, (before * 13 + 5) % 38 + 2)
        lp3 = logprobs_hf(net, ids3)
        leak = max(leak, (lp3[r, last:] - lp[r, last:]).abs().max().item())
    if extra.get("copy_eos_cut", True):
        assert leak < NOISE, f"{name}: fuga entre documentos {leak}"
    else:
        assert leak > 100 * NOISE, "la prueba debería ver la fuga de la copia de R5"
    print(f"{name:13s} suma 1 ±{sum_err:.1e} · entrenamiento vs HF {diff:.1e} · futuro {worst:.0e} · "
          f"documento anterior {leak:.1e}{' (R5: la clave de copia del <eos> ve el documento previo)' if leak > NOISE else ''}")


def check_collisions():
    """Los 16.384² bigramas dan pares (u, v) distintos con los índices de pares_dobles (en CPU, claves uint32)."""
    import numpy as np
    v = 16384
    cur = np.arange(v, dtype=np.int64)
    keys = np.empty(v * v, np.uint32)  # u·65.519 + w < 65.521·65.519 < 2³²
    for prev in range(v):
        u = (65599 * cur + prev) % 65521
        w = (32771 * prev + cur) % 65519
        keys[prev * v : (prev + 1) * v] = u * 65519 + w
    keys.sort()
    dup = int((keys[1:] == keys[:-1]).sum())
    assert dup == 0, dup
    print(f"pares dobles: {v * v:,} bigramas, 0 colisiones conjuntas")


def check_flops():
    """FlopCounterMode (productos de matrices, atención completa) frente a budget() en la receta con todo."""
    from torch.utils.flop_counter import FlopCounterMode
    from train_r6 import CTX, PRESUPUESTO, budget, make_config, muon_groups, parse_args  # noqa: F401
    for piezas in ("", "1,2,3,4,5,6,7,8"):
        a = parse_args(["--nombre", "x", "--piezas", piezas])
        cfg = make_config(a, a.mlp)
        net = R6LM(cfg).cuda()
        ids = torch.randint(2, 16384, (1, CTX + 1), device="cuda")
        x, y = ids[:, :-1], ids[:, 1:]
        with FlopCounterMode(display=False) as fc:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, _ = net.objective(x, y, same_doc_causal(x, EOS))
            nll.mean().backward()
        measured = fc.get_total_flops() / CTX  # por token, atención sin aprovechar la causalidad
        info = budget(net, a, CTX, 0, cfg)
        d = info["desglose"]
        ours = (d["modelo"] + d["atencion"]) / CTX
        # La atención completa cuesta el doble que la causal que contamos (no la copia, que contamos completa).
        full_attn = 6 * CTX * cfg.num_attention_heads * cfg.head_dim * cfg.num_hidden_layers
        print(f"piezas={piezas or '-'}: FlopCounter {measured:.4e}/token · budget (modelo+atención, con atención "
              f"completa) {ours + full_attn:.4e}/token · cociente {measured / (ours + full_attn):.4f}")
        del net
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colisiones", action="store_true")
    ap.add_argument("--flops", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gen = torch.Generator().manual_seed(1)
    check_ngram(gen)
    for name, extra in CONFIGS.items():
        check_config(name, extra, gen)
    if a.colisiones:
        check_collisions()
    if a.flops:
        check_flops()
    print("COMPROBACIONES: ok")


if __name__ == "__main__":
    main()
