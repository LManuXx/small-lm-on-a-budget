"""Modelo con la misma forma que Qwen3 de transformers (se exporta sin trust_remote_code).

Pre-RMSNorm, atención con QK-norm por cabeza antes de RoPE, MLP SwiGLU, sin sesgos y embeddings atados.
Admite máscara por documento (atención solo dentro del mismo documento) para entrenar con filas empalmadas.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention


def rope_cache(length, head_dim, theta, device="cpu"):
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps).to(x.dtype) * self.weight.to(x.dtype)


class Block(nn.Module):
    def __init__(self, width, heads, mlp, head_dim):
        super().__init__()
        self.heads, self.hd = heads, head_dim
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(width), RMSNorm(width)
        self.q_proj = nn.Linear(width, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(width, heads * head_dim, bias=False)
        self.v_proj = nn.Linear(width, heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, width, bias=False)
        self.q_norm, self.k_norm = RMSNorm(head_dim), RMSNorm(head_dim)
        self.gate_proj = nn.Linear(width, mlp, bias=False)
        self.up_proj = nn.Linear(width, mlp, bias=False)
        self.down_proj = nn.Linear(mlp, width, bias=False)

    def forward(self, x, cos, sin, mask):
        b, t, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(b, t, self.heads, self.hd)).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.heads, self.hd).transpose(1, 2)
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        if mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif isinstance(mask, BlockMask):
            a = flex_attention(q, k, v, block_mask=mask)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, -1))
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class QwenLike(nn.Module):
    def __init__(self, vocab, layers, width, heads, mlp, context=1000, head_dim=None, theta=10000.0):
        super().__init__()
        self.cfg = dict(vocab=vocab, layers=layers, width=width, heads=heads, mlp=mlp, context=context,
                        head_dim=head_dim or width // heads, theta=theta)
        hd = self.cfg["head_dim"]
        self.embed_tokens = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList(Block(width, heads, mlp, hd) for _ in range(layers))
        self.norm = RMSNorm(width)
        self.set_context(context)
        for name, p in self.named_parameters():
            if p.dim() >= 2:
                std = 0.02 / math.sqrt(2 * layers) if name.endswith(("o_proj.weight", "down_proj.weight")) else 0.02
                nn.init.normal_(p, 0.0, std)

    def set_context(self, context):
        cos, sin = rope_cache(context, self.cfg["head_dim"], self.cfg["theta"])
        dev = self.embed_tokens.weight.device
        self.register_buffer("cos", cos.to(dev), persistent=False)
        self.register_buffer("sin", sin.to(dev), persistent=False)

    def forward(self, idx, mask=None):
        t = idx.shape[1]
        x = self.embed_tokens(idx)
        for block in self.layers:
            x = block(x, self.cos[:t], self.sin[:t], mask)
        return F.linear(self.norm(x), self.embed_tokens.weight)


def doc_mask(idx, eos=1):
    """Máscara booleana (b, 1, t, t): causal y sin cruzar documentos.

    Cada <eos> abre el documento siguiente, igual que en el examen (prefix_token_id=1 delante del texto):
    la posición del <eos> predice el primer token del documento sin ver el anterior.
    """
    b, t = idx.shape
    doc = torch.cumsum((idx == eos).int(), 1)
    same = doc[:, :, None] == doc[:, None, :]
    causal = torch.ones(t, t, dtype=torch.bool, device=idx.device).tril()
    return (same & causal)[:, None]


def doc_block_mask(idx, eos=1):
    """La misma máscara que doc_mask, en formato disperso de flex_attention (rápido con contexto largo)."""
    b, t = idx.shape
    doc = torch.cumsum((idx == eos).int(), 1)

    def keep(bi, h, q, kv):
        return (q >= kv) & (doc[bi, q] == doc[bi, kv])

    return create_block_mask(keep, b, None, t, t, device=idx.device)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
