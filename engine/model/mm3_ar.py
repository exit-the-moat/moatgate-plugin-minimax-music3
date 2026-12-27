# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Music3 AR stage (backbone + c0 head + RVQ depth decoder) on one p150a. Exit the Moat Ep6, worker mm3.

M1 version: heavy compute on the card (36 backbone layers, the c0 head, the 4 depth layers + 7 audio heads);
host glue per frame (seeded top-50 sampler in float64, CFG mixing, embedding row lookups, sequence assembly).
"""
from __future__ import annotations

import json
import math
import os
import time

import torch
import ttnn

import mm3_tt as T
from mm3_tt import BF16, FP32, TILE, RM, DRAM, to_dev, norm_w, ckc, _free


def load_lm(keys_pred=lambda k: True):
    from safetensors import safe_open
    idx = json.load(open(T.ROOT / "language_model/model.safetensors.index.json"))["weight_map"]
    out = {}
    for f in sorted({idx[k] for k in idx if keys_pred(k)}):
        with safe_open(str(T.ROOT / "language_model" / f), "pt") as sf:
            for k in sf.keys():
                if keys_pred(k):
                    out[k] = sf.get_tensor(k)
    return out


def load_audio():
    from safetensors import safe_open
    d = T.ROOT / "qwen_7B/qwen_7B"
    idx = json.load(open(d / "model.safetensors.index.json"))["weight_map"]
    pre = ("model.audio_extra_embedding", "model.audio_decoder.")
    out = {}
    for f in sorted({idx[k] for k in idx if k.startswith(pre)}):
        with safe_open(str(d / f), "pt") as sf:
            for k in sf.keys():
                if k.startswith(pre):
                    out[k] = sf.get_tensor(k)
    return out


AUDIO_CODE_OFFSET = 151675
STOP = 151670
C0W = 16416   # 16385 c0 columns padded to a tile multiple


class TTBackbone:
    def __init__(self, dev, max_seq: int, B: int = 2, layers=36, log=print):
        self.dev, self.B = dev, B
        self.layers = []
        t0 = time.time()
        for i in range(layers):
            w = load_lm(lambda k, i=i: k.startswith(f"model.layers.{i}."))
            self.layers.append(T.TTBackboneLayer(dev, w, i, max_seq, B))
            if i % 6 == 5:
                log(f"  backbone layer {i} {time.time() - t0:.0f}s")
        w = load_lm(lambda k: k in ("model.norm.weight", "lm_head.weight", "model.embed_tokens.weight"))
        self.n_out = norm_w(w["model.norm.weight"], dev)
        c0_ids = torch.cat([torch.tensor([STOP]), torch.arange(AUDIO_CODE_OFFSET, AUDIO_CODE_OFFSET + 16384)])
        lm = w["lm_head.weight"][c0_ids].float()                       # [16385, 4096]
        lmp = torch.zeros(C0W, 4096)
        lmp[: lm.shape[0]] = lm
        self.lm = to_dev(lmp.T.to(torch.bfloat16), dev)               # [4096, 16416]
        self.embed = w["model.embed_tokens.weight"]                   # host bf16 table (prompt + c0 rows)
        self.rope = T.rope_setup(dev, B, max_seq)
        self.trans = self.rope.get_both_trans_mats()["decode"]
        self.ck_lm = ckc(dev, ttnn.MathFidelity.HiFi4, True)
        self.ck_n = ckc(dev, ttnn.MathFidelity.HiFi4, True)

    def step(self, x_host: torch.Tensor, pos: int):
        """x_host [B, 4096] fp32 embeddings at position pos -> (hidden tt [1,1,B,4096] normed, logits tt fp32)."""
        x = to_dev(x_host[None, None].to(torch.bfloat16), self.dev)
        pt, ri = T.pos_tensors(self.dev, self.rope, pos, self.B)
        rot = self.rope.get_rot_mats(ri)
        for lay in self.layers:
            x = lay(x, pt, rot, self.trans)
        h = ttnn.rms_norm(x, epsilon=1e-6, weight=self.n_out, compute_kernel_config=self.ck_n)
        ttnn.deallocate(x)
        lg = ttnn.linear(h, self.lm, dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ck_lm)
        ttnn.deallocate(pt)
        return h, lg


class TTDepthLayer:
    def __init__(self, dev, w, i):
        p = f"model.audio_decoder.layers.{i}."
        qkv = torch.cat([w[p + f"self_attn.{n}_proj.weight"] for n in "qkv"], 0)
        self.wqkv = to_dev(qkv.T, dev)
        self.wo = to_dev(w[p + "self_attn.o_proj.weight"].T, dev)
        self.wg = to_dev(w[p + "mlp.gate_proj.weight"].T, dev)
        self.wu = to_dev(w[p + "mlp.up_proj.weight"].T, dev)
        self.wd = to_dev(w[p + "mlp.down_proj.weight"].T, dev)
        self.n_in = norm_w(w[p + "input_layernorm.weight"], dev)
        self.n_post = norm_w(w[p + "post_attention_layernorm.weight"], dev)
        self.ck = ckc(dev, getattr(ttnn.MathFidelity, os.environ.get("MM3_DP_FID", "HiFi2")), True)
        self.ck4 = ckc(dev, ttnn.MathFidelity.HiFi4, True)

    def __call__(self, x):
        """x [2,1,32,4096] (rows = positions; causal) -> same shape."""
        h = ttnn.rms_norm(x, epsilon=1e-6, weight=self.n_in, compute_kernel_config=self.ck4)
        qkv = ttnn.linear(h, self.wqkv, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)
        ttnn.deallocate(h)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=16, num_kv_heads=16, transpose_k_heads=False,
                                                         memory_config=DRAM)
        ttnn.deallocate(qkv)
        a = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / 16.0,
                                                          compute_kernel_config=self.ck4)
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
        ac = ttnn.experimental.nlp_concat_heads(a, memory_config=DRAM)
        ttnn.deallocate(a)
        o = ttnn.linear(ac, self.wo, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)
        ttnn.deallocate(ac)
        x1 = ttnn.add(x, o, memory_config=DRAM)
        ttnn.deallocate(o)
        h = ttnn.rms_norm(x1, epsilon=1e-6, weight=self.n_post, compute_kernel_config=self.ck4)
        g = ttnn.linear(h, self.wg, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck, activation="silu")
        u = ttnn.linear(h, self.wu, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)
        ttnn.deallocate(h)
        gu = ttnn.multiply(g, u, memory_config=DRAM)
        ttnn.deallocate(g); ttnn.deallocate(u)
        d = ttnn.linear(gu, self.wd, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)
        ttnn.deallocate(gu)
        x2 = ttnn.add(x1, d, memory_config=DRAM)
        ttnn.deallocate(d); ttnn.deallocate(x1)
        return x2


class TTDepth:
    def __init__(self, dev, w=None):
        w = w or load_audio()
        self.dev = dev
        p = "model.audio_decoder."
        self.layers = [TTDepthLayer(dev, w, i) for i in range(4)]
        self.n_out = norm_w(w[p + "norm.weight"], dev)
        self.wproj = to_dev(w[p + "projection.weight"].T, dev)
        pos = torch.zeros(32, 4096)
        pos[:16] = w[p + "pos_embedding.weight"].float()
        self.pos = to_dev(pos[None, None].to(torch.bfloat16), dev)    # [1,1,32,4096]
        self.heads = [to_dev(w[p + f"audio_heads.{i}.weight"].T, dev) for i in range(7)]
        self.extra = w["model.audio_extra_embedding.weight"]          # host bf16 [7168, 4096]
        self.ck = ckc(dev, ttnn.MathFidelity.HiFi2, True)
        self.ck4 = ckc(dev, ttnn.MathFidelity.HiFi4, True)

    def project(self, rows_tt):
        return ttnn.linear(rows_tt, self.wproj, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)

    def run(self, seq_tt, i):
        """seq_tt [2,1,32,4096] projected rows (positions 0..i valid) -> (out rows [2,4096] host, logits [2,1024] host)."""
        x = ttnn.add(seq_tt, self.pos, memory_config=DRAM)
        for lay in self.layers:
            x = lay(x)
        h = ttnn.rms_norm(x, epsilon=1e-6, weight=self.n_out, compute_kernel_config=self.ck4)
        ttnn.deallocate(x)
        hr = ttnn.slice(h, [0, 0, i, 0], [2, 1, i + 1, 4096])          # [2,1,1,4096]
        ttnn.deallocate(h)
        hr2 = ttnn.reshape(hr, (1, 1, 2, 4096))
        lg = ttnn.linear(hr2, self.heads[i - 1], dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ck4)
        out = ttnn.to_torch(hr2).float().reshape(2, 4096)
        lgh = ttnn.to_torch(lg).float().reshape(2, 1024)
        ttnn.deallocate(hr2); ttnn.deallocate(lg)
        return out, lgh
