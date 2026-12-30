"""R6: R5 (Transformer causal con copia, memoria de pares y máscara por documento) más piezas activables.

Se usa tal cual para entrenar y para evaluar con transformers (trust_remote_code=True): el mismo código
produce la pérdida de entrenamiento y las log-probabilidades del examen.

Con la configuración por defecto es R5, salvo una corrección: la clave de copia de un <eos> ya no suma el
estado del token anterior, que pertenece al documento previo (`copy_eos_cut`; con False es R5 bit a bit).

Piezas nuevas (todas apagadas por defecto):
1. `ngram`: rama de continuación causal exacta de n-gramas 1..4 dentro del documento. Para la posición i busca
   las j < i del mismo documento cuyo sufijo de k tokens coincide con el de i y reparte probabilidad sobre el
   token que siguió a j (pesos 1/8/64/512 por orden). Sin parámetros; una puerta la mezcla con softmax y copia.
3. `num_key_value_heads`: atención con GQA (forma 16 × 640 con 10 cabezas de consulta y 5 de clave/valor).
4. `dual_pairs`: pares con doble índice coprimo (65.521 y 65.519 filas × 32) sin colisiones conjuntas, y
   `trigrams`: tabla hash de trigramas con proyección y puerta.
5. `copy_null` y `copy_heads`: copia con columna nula (la masa que no copia vuelve a la softmax) y varias cabezas
   mezcladas por un enrutador.
6. `conv` (convolución causal depthwise corta, cortada en <eos>, antes de QKV y del FFN), `value_residual`,
   `unet` (saltos simétricos de la primera mitad de capas a la segunda) y `lag2` (embedding de hace dos tokens).
7. `act="xielu"`, `z_loss` (solo pérdida de entrenamiento) y `logit_calib` (calibración afín de los logits).
4b. `ple`: la memoria léxica (pares y trigramas) se inyecta también en cada capa con una lectura pequeña y una
   puerta por canal (N-gram PLE, Jamarlli #98), y `canon`: los índices de pares y trigramas se calculan sobre
   ids canónicos (mismo token salvo mayúsculas, NFKC y espacio inicial; tabla fija guardada en el checkpoint).
(La pieza 2, NorMuon V4, y la 8, plan 1-sqrt, están en train_r6.py.)

Nada mira tokens futuros ni cruza un <eos> hacia el documento anterior: el <eos> abre el documento siguiente,
como el prefijo del examen.

Créditos: Cauce (EduardGilM, cervanteslabs/parametro-golfo #37, #44 y #48, Apache-2.0), que cita Bigram Hash,
SmearGate, XSA y EMA de openai/parameter-golf, y modded-nanogpt. Las piezas 1, 3, 4, 5 (null-key), 6 y 7 siguen
Tramontana/Pícaro (ArthurOstapenko, #81 y #82, Apache-2.0, experimentos/picaro/model_frontier.py), que a su vez
acredita Brétema (rubenfb23, #75–#78: continuación de sufijo y pares coprimos). Copia de 2 cabezas con
enrutador: Lexical SplineKAN (EduardGilM, #89). xIELU: Huang y Schlag (2025), usada en Apertus. Value residual:
ResFormer (Zhou et al., 2024). Reimplementado aquí, no copiado.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
except ImportError:  # pragma: no cover
    BlockMask, flex_attention = (), None

NGRAM_ORDERS = 4


class R6Config(PretrainedConfig):
    model_type = "r6golfo"

    def __init__(self, vocab_size=16384, hidden_size=768, num_hidden_layers=12, head_dim=64, intermediate_size=2176,
                 num_key_value_heads=None, pointer=64, copy_scale=1.65, copy_heads=1, copy_null=False,
                 copy_eos_cut=True, pairs=65536, pair_dim=64, dual_pairs=False, dual_p1=65521, dual_p2=65519,
                 trigrams=0, trigram_dim=32, ngram=False, ngram_weights=(1.0, 8.0, 64.0, 512.0), xsa=True,
                 gated=True, doc_mask=True, conv=0, value_residual=False, unet=False, lag2=False, act="relu2",
                 z_loss=0.0, logit_calib=False, ple=0, canon=False, rope_theta=10000.0, max_position_embeddings=1000, bos_token_id=0,
                 eos_token_id=1, tie_word_embeddings=False, use_cache=False, **kw):
        self.vocab_size, self.hidden_size, self.num_hidden_layers = vocab_size, hidden_size, num_hidden_layers
        self.head_dim, self.intermediate_size = head_dim, intermediate_size
        self.num_attention_heads = hidden_size // head_dim
        self.num_key_value_heads = num_key_value_heads or self.num_attention_heads
        assert self.num_attention_heads % self.num_key_value_heads == 0
        self.pointer, self.copy_scale, self.copy_heads, self.copy_null = pointer, copy_scale, copy_heads, copy_null
        self.copy_eos_cut = copy_eos_cut
        self.pairs, self.pair_dim, self.dual_pairs, self.dual_p1, self.dual_p2 = pairs, pair_dim, dual_pairs, dual_p1, dual_p2
        self.trigrams, self.trigram_dim = trigrams, trigram_dim
        self.ngram, self.ngram_weights = ngram, tuple(ngram_weights)
        self.xsa, self.gated, self.doc_mask, self.rope_theta = xsa, gated, doc_mask, rope_theta
        self.conv, self.value_residual, self.unet, self.lag2 = conv, value_residual, unet, lag2
        self.act, self.z_loss, self.logit_calib = act, z_loss, logit_calib
        self.ple, self.canon = ple, canon
        self.max_position_embeddings = max_position_embeddings
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id,
                         tie_word_embeddings=tie_word_embeddings, use_cache=use_cache, **kw)


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def doc_ids(ids, eos):
    """Número de documento de cada posición. El <eos> abre el documento siguiente, como el prefijo del examen."""
    return ids.eq(eos).cumsum(-1)


def same_doc_causal(ids, eos):
    """Máscara booleana (b, t, t): j <= i y del mismo documento."""
    doc = doc_ids(ids, eos)
    return (doc[:, :, None] == doc[:, None, :]).tril()


def shift_back(x, k, value=0):
    """x[:, i - k] en la posición i (relleno con `value` al principio)."""
    if k == 0:
        return x
    pad = (k, 0) if x.dim() == 2 else (0, 0, k, 0)
    return F.pad(x[:, :-k], pad, value=value)


def ngram_continuation(ids, doc, weights):
    """Rama n-grama exacta. Devuelve (pesos (b, t, t) que suman 1 o 0 por fila, token continuación (b, t), hay).

    m_k[i, j] = (ids[i-l] == ids[j-l] para l < k) y j < i, con j-l (y por tanto i-l) en el documento de i.
    El peso de j es la suma de weights[k-1] - weights[k-2] sobre los órdenes que casan (1, 8, 64, 512 acumulados)
    y su continuación es ids[j + 1], que como j < i ya es un token leído (j + 1 <= i).
    """
    b, t = ids.shape
    strict = torch.ones(t, t, dtype=torch.bool, device=ids.device).tril(-1)
    m = (ids[:, :, None] == ids[:, None, :]) & (doc[:, :, None] == doc[:, None, :]) & strict
    w = m.float() * weights[0]
    for k in range(1, len(weights)):
        # Casa también el token k posiciones antes, en el mismo documento que i.
        same = shift_back(ids, k, -1)
        ok = (same[:, :, None] == same[:, None, :]) & (doc[:, :, None] == shift_back(doc, k, -1)[:, None, :])
        m = m & ok
        w = w + m.float() * (weights[k] - weights[k - 1])
    total = w.sum(-1, keepdim=True)
    has = total.squeeze(-1) > 0
    return w / total.clamp_min(1e-30), F.pad(ids[:, 1:], (0, 1)), has


class CausalConv(nn.Module):
    """Convolución causal depthwise de k pasos, identidad al empezar, que no mira antes del <eos> del documento."""

    def __init__(self, d, k):
        super().__init__()
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x, doc):
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, min(w.size(0), x.size(1))):
            keep = (shift_back(doc, off, -1) == doc).unsqueeze(-1).to(x.dtype)
            out = out + shift_back(x, off) * keep * w[off]
        return out


class XIELU(nn.Module):
    """xIELU: cuadrática entrenable en la parte positiva y exponencial integrada en la negativa."""

    def __init__(self, alpha_p=0.8, alpha_n=0.8, beta=0.5):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_p))))
        self.alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_n))))
        self.beta = beta

    def forward(self, x):
        ap, an = F.softplus(self.alpha_p).to(x.dtype), F.softplus(self.alpha_n).to(x.dtype)
        neg = an * torch.expm1(x.clamp(-10.0, 0.0)) - an * x + self.beta * x
        return torch.where(x > 0, ap * x * x + self.beta * x, neg)


class Block(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.heads, self.kv, self.xsa = c.num_attention_heads, c.num_key_value_heads, c.xsa
        self.kv_dim = self.kv * c.head_dim
        self.qkv, self.proj = nn.Linear(d, d + 2 * self.kv_dim, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.mix = nn.Parameter(torch.zeros(d))
        # Puerta por cabeza calculada con los primeros `heads` canales: casi gratis. Empieza en ×1.
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated else None
        # Piezas nuevas: solo existen si están activas, para que R6 sin ellas tenga los mismos parámetros que R5.
        if c.value_residual and index > 0:
            self.vres = nn.Parameter(torch.full((self.kv, 1, 1), 0.15))
        if c.conv:
            self.conv_a, self.conv_f = CausalConv(d, c.conv), CausalConv(d, c.conv)
        if c.act == "xielu":
            self.act = XIELU()

    def forward(self, x, x0, cos, sin, mask, doc=None, v0=None):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype) * x0
        z = norm(x)
        if hasattr(self, "conv_a"):
            z = self.conv_a(z, doc)
        if self.kv == self.heads:
            q, k, v = self.qkv(z).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            q, k, v = self.qkv(z).split([d, self.kv_dim, self.kv_dim], -1)
            q = q.view(b, t, self.heads, -1).transpose(1, 2)
            k, v = (u.view(b, t, self.kv, -1).transpose(1, 2) for u in (k, v))
        v_first = v
        if hasattr(self, "vres") and v0 is not None:
            v = v + self.vres.to(v.dtype) * (v0 - v)
        q = rope(norm(q), cos, sin) * self.gain.to(q.dtype)
        k = rope(norm(k), cos, sin)
        extra = {"enable_gqa": True} if self.kv != self.heads else {}
        if mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, **extra)
        elif isinstance(mask, BlockMask):
            a = flex_attention(q, k, v, block_mask=mask, **extra)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None], **extra)
        if self.xsa:  # quita a la salida su componente sobre el valor propio
            u = F.normalize(v if not extra else v.repeat_interleave(self.heads // self.kv, 1), dim=-1)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            g = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads).to(z.dtype))
            a = a * (2 * g.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, d))
        if not (hasattr(self, "conv_f") or hasattr(self, "act")):
            return x + self.down(F.relu(self.up(norm(x))).square()), v_first
        z = norm(x)
        if hasattr(self, "conv_f"):
            z = self.conv_f(z, doc)
        u = self.up(z)
        u = self.act(u) if hasattr(self, "act") else F.relu(u).square()
        return x + self.down(u), v_first


class R6LM(PreTrainedModel):
    config_class = R6Config
    base_model_prefix = "r6"
    _supports_sdpa = True
    _tied_weights_keys = []

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        if c.dual_pairs:
            # Dos tablas con índices módulo primos distintos: el par (u, v) es único para los 16.384² bigramas.
            self.pairs_a = nn.Embedding(c.dual_p1, c.pair_dim // 2)
            self.pairs_b = nn.Embedding(c.dual_p2, c.pair_dim - c.pair_dim // 2)
            self.pair_proj = nn.Linear(c.pair_dim, d, bias=False)
            self.pair_gate = nn.Linear(d, 1, bias=False)
        elif c.pairs:
            self.pairs = nn.Embedding(c.pairs, c.pair_dim)
            self.pair_proj = nn.Linear(c.pair_dim, d, bias=False)
            self.pair_gate = nn.Linear(d, 1, bias=False)
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.num_hidden_layers))
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        if c.pointer:
            self.pointer_proj = nn.Linear(d, 3 * c.pointer * c.copy_heads, bias=False)
            self.copy_gate = nn.Linear(d, 1, bias=False)
        # Piezas nuevas, después de las de R5 para no alterar su inicialización.
        if c.trigrams:
            self.trigrams = nn.Embedding(c.trigrams, c.trigram_dim)
            self.tri_proj = nn.Linear(c.trigram_dim, d, bias=False)
            self.tri_gate = nn.Linear(d, 1, bias=False)
        if c.lag2:
            self.lag2 = nn.Parameter(torch.zeros(d))
        if c.unet:
            self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))
        if c.pointer and c.copy_heads > 1:
            self.copy_router = nn.Linear(d, c.copy_heads, bias=False)
        if c.ngram:
            self.ngram_gate = nn.Linear(d, 1, bias=False)
        if c.logit_calib:
            self.calib = nn.Parameter(torch.zeros(2))
        if c.ple:
            mem = (c.pair_dim if (c.pairs or c.dual_pairs) else 0) + (c.trigram_dim if c.trigrams else 0)
            assert mem, "ple necesita pares o trigramas"
            self.ple_read = nn.ModuleList(nn.Linear(mem, c.ple, bias=False) for _ in range(c.num_hidden_layers))
            self.ple_gate = nn.ModuleList(nn.Linear(d, c.ple, bias=False) for _ in range(c.num_hidden_layers))
            self.ple_out = nn.ModuleList(nn.Linear(c.ple, d, bias=False) for _ in range(c.num_hidden_layers))
        if c.canon:  # en float para que la media móvil de los pesos la deje intacta
            self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.float32), persistent=True)
        self.post_init()
        for layer in self.layers:
            for p in (layer.proj.weight, layer.down.weight):
                nn.init.normal_(p, std=0.02 / (2 * c.num_hidden_layers) ** 0.5)
        nn.init.normal_(self.head.weight, std=0.007)
        for m in getattr(self, "ple_out", ()):
            nn.init.normal_(m.weight, std=0.02 / (2 * c.num_hidden_layers) ** 0.5)
        for name in ("pair_gate", "copy_gate", "tri_gate", "copy_router", "ngram_gate"):
            if hasattr(self, name):
                nn.init.zeros_(getattr(self, name).weight)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def _rope(self, t, device, dtype):
        half = self.config.head_dim // 2
        inv = self.config.rope_theta ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
        ang = torch.arange(t, device=device, dtype=torch.float32)[:, None] * inv
        return ang.cos().to(dtype), ang.sin().to(dtype)

    def trunk(self, ids, mask=None):
        """Estados finales normalizados. mask: None (causal sin documentos), BlockMask o booleana (b, t, t)."""
        c, eos = self.config, self.config.eos_token_id
        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        emb = x
        prev = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev * ids.ne(eos).unsqueeze(-1).to(x.dtype)
        if c.lag2:  # token de hace dos posiciones, si ni él ni el siguiente abren documento
            keep = ids.ne(eos) & shift_back(ids, 1, eos).ne(eos)
            x = x + self.lag2.to(x.dtype) * shift_back(emb, 2) * keep.unsqueeze(-1).to(x.dtype)
        # Índices de la memoria léxica: ids canónicos si `canon` (el <eos> y el <bos> no cambian).
        hid = self.canon_table[ids].long() if c.canon else ids
        prev_id = F.pad(hid[:, :-1], (1, 0), value=eos).masked_fill(ids.eq(eos), eos)
        mem = []
        if c.dual_pairs:
            u = (65599 * hid + prev_id) % c.dual_p1
            v = (32771 * prev_id + hid) % c.dual_p2
            e = torch.cat((self.pairs_a(u), self.pairs_b(v)), -1)
            mem.append(e)
            extra = norm(self.pair_proj(norm(e.to(x.dtype))))
            x = x + extra * (self.pair_gate(x) - 1.5).sigmoid()
        elif c.pairs:
            h = ((prev_id * 64513) ^ (hid * 92821)) % c.pairs
            e = self.pairs(h)
            mem.append(e)
            extra = norm(self.pair_proj(norm(e.to(x.dtype))))
            x = x + extra * (self.pair_gate(x) - 1.5).sigmoid()
        if c.trigrams:
            first = ids.eq(eos) | shift_back(ids, 1, eos).eq(eos)  # el token anterior abre documento
            prev2 = shift_back(prev_id, 1, eos).masked_fill(first, eos)
            h3 = ((prev2 * 104729) ^ (prev_id * 64513) ^ (hid * 92821)) % c.trigrams
            e3 = self.trigrams(h3)
            mem.append(e3)
            extra = norm(self.tri_proj(norm(e3.to(x.dtype))))
            x = x + extra * (self.tri_gate(x) - 2.0).sigmoid()
        x0 = x
        mem = norm(torch.cat(mem, -1).to(x.dtype)) if c.ple else None
        cos, sin = self._rope(ids.size(1), ids.device, x.dtype)
        doc = doc_ids(ids, eos) if c.conv else None
        v0, skips, half = None, [], c.num_hidden_layers // 2
        for i, layer in enumerate(self.layers):
            if c.unet and i >= c.num_hidden_layers - half:
                j = c.num_hidden_layers - 1 - i
                x = x + self.unet_scales[j].to(x.dtype) * skips[j]
            x, v = layer(x, x0, cos, sin, mask, doc, v0)
            if c.ple:  # lectura de la memoria léxica con puerta por canal según el estado
                x = x + self.ple_out[i](F.silu(self.ple_gate[i](norm(x))) * norm(self.ple_read[i](mem)))
            if v0 is None and c.value_residual:
                v0 = v
            if c.unet and i < half:
                skips.append(x)
        return norm(x)

    def _copy(self, x, ids, allowed):
        """Reparto de copia (b, t, t) sobre posiciones del documento y masa nula (b, t) o None."""
        c, hh, p = self.config, self.config.copy_heads, self.config.pointer
        q, before, current = self.pointer_proj(x).chunk(3, -1)
        # La clave de j combina el estado anterior a j y el token j, que es lo que se copia. En un <eos> el
        # estado anterior es del documento previo: con copy_eos_cut no se usa.
        before = F.pad(before[:, :-1], (0, 0, 1, 0))
        if c.copy_eos_cut:
            before = before * ids.ne(c.eos_token_id).unsqueeze(-1).to(before.dtype)
        key = current + before
        b, t = ids.shape
        if hh > 1:
            q, key = (u.view(b, t, hh, p).transpose(1, 2) for u in (q, key))
        score = (norm(q) @ norm(key).mT).float() * (c.copy_scale * p ** -0.5)
        mask = allowed if hh == 1 else allowed[:, None]
        score = score.masked_fill(~mask, -torch.inf)
        null = None
        if c.copy_null:
            full = torch.cat((score, score.new_zeros(*score.shape[:-1], 1)), -1).softmax(-1)
            copy, null = full[..., :-1], full[..., -1]
        else:
            copy = score.softmax(-1)
        if hh > 1:
            route = self.copy_router(x).float().softmax(-1).transpose(1, 2)  # (b, heads, t)
            copy = (copy * route.unsqueeze(-1)).sum(1)
            null = (null * route).sum(1) if null is not None else None
        return copy, null

    def parts(self, ids, mask=None):
        """Logits del vocabulario, ramas [(reparto (b, t, t), token que aporta cada posición (b, t))] y
        log-pesos y pesos de la mezcla [softmax, rama 1, …] (cada uno (b, t)).

        Sin n-gramas ni columna nula, los pesos son los de R5: sigmoide de la puerta de copia.
        """
        c = self.config
        x = self.trunk(ids, mask)
        logits = self.head(x)
        if c.logit_calib:
            logits = logits.float()
            logits = logits + F.logsigmoid(self.calib[0] * logits + self.calib[1])
        if not (c.pointer or c.ngram):
            return logits, [], [None], [None]
        allowed = same_doc_causal(ids, c.eos_token_id)
        branches, gates = [], [torch.zeros(ids.shape, device=ids.device)]
        null = None
        if c.pointer:
            copy, null = self._copy(x, ids, allowed)
            branches.append((copy, ids))
            gates.append(self.copy_gate(x).squeeze(-1).float() - 2)
        if c.ngram:
            cont, nxt, has = ngram_continuation(ids, doc_ids(ids, c.eos_token_id), c.ngram_weights)
            branches.append((cont, nxt))
            gates.append((self.ngram_gate(x).squeeze(-1).float() - 2).masked_fill(~has, -torch.inf))
        if len(gates) == 2 and null is None:  # como R5
            g = gates[1]
            return logits, branches, [F.logsigmoid(-g), F.logsigmoid(g)], [(-g).sigmoid(), g.sigmoid()]
        logw = list(torch.stack(gates, -1).log_softmax(-1).unbind(-1))
        if null is not None:  # la masa nula de la copia vuelve a la softmax
            logw[0] = torch.logaddexp(logw[0], logw[1] + null.clamp_min(1e-30).log())
        return logits, branches, logw, [lw.exp() for lw in logw]

    def objective(self, ids, y, mask=None):
        """NLL de cada objetivo (b, t) bajo la mezcla, sin materializar (b, t, vocab), y z-loss por fila (b,) o None."""
        logits, branches, logw, _ = self.parts(ids, mask)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        zl = logits.float().logsumexp(-1).square().mean(-1) if self.config.z_loss else None
        if not branches:
            return ce, zl
        terms = [logw[0] - ce]
        for (dist, tok), lw in zip(branches, logw[1:]):
            hit = (dist * (tok[:, None, :] == y[:, :, None])).sum(-1)
            terms.append(lw + hit.clamp_min(1e-30).log())
        if len(terms) == 2:
            return -torch.logaddexp(*terms), zl
        return -torch.stack(terms, -1).logsumexp(-1), zl

    def token_nll(self, ids, y, mask=None):
        return self.objective(ids, y, mask)[0]

    def log_probs(self, ids, mask=None):
        """Log-probabilidades (b, t, vocab) de la mezcla: lo que ve lm-eval como «logits»."""
        logits, branches, _, w = self.parts(ids, mask)
        if not branches:
            return logits.float().log_softmax(-1)
        prob = logits.float().softmax(-1) * w[0].unsqueeze(-1)
        for (dist, tok), wb in zip(branches, w[1:]):
            prob.scatter_add_(-1, tok[:, None, :].expand_as(dist), dist * wb.unsqueeze(-1))
        return prob.clamp_min(1e-38).log()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not bool(attention_mask[:, 0].all()):
            raise ValueError("R6 solo admite relleno a la derecha")
        mask = same_doc_causal(input_ids, self.config.eos_token_id) if self.config.doc_mask else None
        logp = self.log_probs(input_ids, mask)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)


R6Config.register_for_auto_class()
R6LM.register_for_auto_class("AutoModelForCausalLM")
