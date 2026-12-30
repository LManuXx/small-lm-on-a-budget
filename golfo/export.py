#!/usr/bin/env python3
"""Exporta un modelo QwenLike a Qwen3ForCausalLM de transformers (sin trust_remote_code) y comprueba logits.

  python golfo/export.py resultados/NOMBRE [--contexto 4096]
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import TOKENIZER  # noqa: E402
from model import QwenLike  # noqa: E402

RENAME = {"input_layernorm": "input_layernorm", "post_attention_layernorm": "post_attention_layernorm",
          "q_proj": "self_attn.q_proj", "k_proj": "self_attn.k_proj", "v_proj": "self_attn.v_proj",
          "o_proj": "self_attn.o_proj", "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm",
          "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj", "down_proj": "mlp.down_proj"}


def to_hf(net, context, out):
    c = net.cfg
    cfg = Qwen3Config(vocab_size=c["vocab"], hidden_size=c["width"], intermediate_size=c["mlp"],
                      num_hidden_layers=c["layers"], num_attention_heads=c["heads"], num_key_value_heads=c["heads"],
                      head_dim=c["head_dim"], hidden_act="silu", max_position_embeddings=context, rms_norm_eps=1e-6,
                      rope_theta=c["theta"], tie_word_embeddings=True, attention_bias=False, use_sliding_window=False,
                      bos_token_id=0, eos_token_id=1, torch_dtype="float32")
    sd = {}
    for k, v in net.state_dict().items():
        if k.startswith("layers."):
            _, i, mod, p = k.split(".")
            sd[f"model.layers.{i}.{RENAME[mod]}.{p}"] = v
        else:
            sd[f"model.{k}"] = v
    hf = Qwen3ForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)
    PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                            clean_up_tokenization_spaces=False).save_pretrained(out)
    return hf


@torch.no_grad()
def check(net, hf, length):
    x = torch.randint(2, net.cfg["vocab"], (2, length))
    x[:, 0] = 1
    a, b = net.float().eval()(x), hf.float().eval()(x).logits
    return (a - b).abs().max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--contexto", type=int)
    a = ap.parse_args()
    info = json.loads((a.carpeta / "config.json").read_text())["args"]
    ctx = a.contexto or info.get("contexto", 1000)
    net = QwenLike(16384, info["capas"], info["d"], info["cabezas"], info["mlp"], context=ctx, theta=info["theta"])
    net.load_state_dict(torch.load(a.carpeta / "modelo.pt", map_location="cpu", weights_only=True))
    out = a.carpeta / "hf"
    hf = to_hf(net, ctx, out)
    diff = check(net, hf, min(ctx, 512))
    print(f"exportado en {out}; diferencia máxima de logits {diff:.2e}")
    assert diff < 1e-3, "la exportación no reproduce el modelo"


if __name__ == "__main__":
    main()
