# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Music3 CPU reference (Exit the Moat, Episode 6, worker mm3).

A standalone, torch-only re-implementation of the inference path of
sgl-project/sglang-omni `sglang_omni/models/minimax_music3/` (commit 38e8a268, Apache-2.0),
cross-checked against the MLX native runtime (`sglang_omni_mlx/native/src/music3/`).
Modified from the original: no SGLang engine, no CUDA paths, explicit fp32 compute, dumps.

Stages:
  backbone  Qwen3-8B layout (36 layers, 4096, GQA 32/8, head 128, qk-norm), 2 rows (cond, uncond)
  c0        logits on [stop, 16384 codes], CFG 1.5 masked to cond's top-50, top-50, seeded Gumbel
  depth     4-layer RVQ depth decoder (16 heads x 256), c1..c7, CFG 1.5, top-50, seeded Gumbel
  feedback  (embed(c0) + sum audio_extra_embedding(c1..c7)) * 8**-0.5
  acoustic  windows of 200 frames, hop 100: condition (8-layer softmax mix, conv k3 -> 2048,
            nearest to 689 latents), DiT 36 x 2048 Euler 30 steps CFG 1.7, DAV (DAC decoder,
            2 x 64 -> stereo 44.1 kHz), crop + concat, resample to 32 kHz.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(os.environ.get("MM3_WEIGHTS_DIR", "/models/minimax-music3"))

# ---------------------------------------------------------------- prompt (prompt.py, verbatim logic)
SPECIAL = {
    "<|im_start|>": 151644, "<|im_end|>": 151645, "<|audio_cfg|>": 151654,
    "<|audio_start|>": 151669, "<|audio_end|>": 151670,
}
AUDIO_CODE_OFFSET = 151675
C0_VOCAB = 16384
_SPECIAL_TAG_RE = re.compile(r"<\|([^|]*)\|>")
_LEADING_TAGS_RE = re.compile(r"^[ \t]*((?:\[[^\]]+\][ \t]*)+)")


def strip_markdown_residuals(text):
    if not text:
        return text
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
        line = re.sub(r"^\s*[*+-]\s+", "", line)
        line = re.sub(r"^\s*\*\s+", "", line)
        while "**" in line:
            upd = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
            if upd == line:
                break
            line = upd
        line = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", line)
        out.append(line.rstrip())
    text = "\n".join(out)
    return re.sub(r"^\s*[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)


def clean_caption(caption):
    def _special(m):
        inner = m.group(1).strip()
        parts = inner.split(None, 1)
        return f"{parts[0]} is {parts[1]}" if len(parts) == 2 else inner
    text = _SPECIAL_TAG_RE.sub(_special, caption)
    text = strip_markdown_residuals(text).replace("• ", "").replace("    ", "")
    return re.sub(r"\n{2,}", "\n", text)


def normalize_lyrics(lyrics):
    out = []
    for line in lyrics.split("\n"):
        m = _LEADING_TAGS_RE.match(line)
        out.append(m.group(1).strip() if m else line)
    text = "\n".join(out)
    text = text.replace("] ", "]\n").replace(" [", "\n[").replace(" ^ ", "\n")
    text = re.sub(r"\[([^\]]+)\]", lambda m: f"[{m.group(1).lower()}]", text)
    return f"[start]\n{text}"


def build_prompt(caption, lyrics):
    return ("<|im_start|><|caption_start|>" + clean_caption(caption) + "<|caption_end|><|lyrics_start|>"
            + normalize_lyrics(lyrics) + "<|lyrics_end|><|im_end|><|audio_start|>")


def tokenize(prompt):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "qwen_7B/qwen3-8B-tokenizer-music/tokenizer.json"))
    ids = tok.encode(prompt, add_special_tokens=False).ids
    for t, v in SPECIAL.items():
        assert tok.token_to_id(t) == v, (t, tok.token_to_id(t))
    return ids


def uncond_ids(ids):
    u = list(ids)
    u[1:-2] = [SPECIAL["<|audio_cfg|>"]] * (len(u) - 3)
    return u


# ---------------------------------------------------------------- seeds + sampler (sglang 0.5.23)
def derive_sampling_seed(namespace, public_seed):
    d = hashlib.blake2b(":".join([namespace, str(public_seed)]).encode(), digest_size=8).digest()
    return int.from_bytes(d, "little") & 0x7FFFFFFF


def derive_seed(seed, *parts):
    d = hashlib.blake2b(digest_size=8, person=b"minimax-ttm")
    d.update(int(seed).to_bytes(8, "little", signed=False))
    for p in parts:
        raw = str(p).encode()
        d.update(len(raw).to_bytes(4, "little"))
        d.update(raw)
    return int.from_bytes(d.digest(), "little") & ((1 << 63) - 1)


M32 = np.uint64(0xFFFFFFFF)


def _rotl(x, r):
    return ((x << np.uint64(r)) | (x >> np.uint64(32 - r))) & M32


def _mix(h, k):
    k = (k * np.uint64(0xCC9E2D51)) & M32
    k = _rotl(k, 15)
    k = (k * np.uint64(0x1B873593)) & M32
    h = h ^ k
    h = _rotl(h, 13)
    return (h * np.uint64(5) + np.uint64(0xE6546B64)) & M32


def murmur_hash32(seed: int, pos: int, ncols: int) -> np.ndarray:
    """sglang murmur_hash32_kernel for one row: uint32 per column (held in uint64)."""
    s = np.uint64(seed)
    h = np.zeros(ncols, dtype=np.uint64)
    h = _mix(h, np.full(ncols, s & M32, dtype=np.uint64))
    h = _mix(h, np.full(ncols, (s >> np.uint64(32)) & M32, dtype=np.uint64))
    h = _mix(h, np.full(ncols, np.uint64(pos) & M32, dtype=np.uint64))
    h = _mix(h, np.arange(ncols, dtype=np.uint64))
    h = h ^ np.uint64(16)
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x85EBCA6B)) & M32
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xC2B2AE35)) & M32
    h ^= h >> np.uint64(16)
    return h


def gumbel_row(seed: int, pos: int, ncols: int) -> np.ndarray:
    """float64 Gumbel noise exactly as sglang multinomial_with_seed builds it."""
    x = murmur_hash32(seed, pos, ncols).astype(np.float64) / float(0xFFFFFFFF)
    with np.errstate(divide="ignore"):
        x = np.log(x)
    x = np.clip(x, np.finfo(np.float64).min, -(2.0 ** -32))
    return -np.log(-x)


TOP_K = 50


def topk_mask(values: Tensor) -> Tensor:
    values = torch.nan_to_num(values.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
    thr = torch.topk(values, TOP_K, dim=-1).values[..., -1, None]
    return values.masked_fill(values < thr, -float("inf"))


def sample_seeded(values: Tensor, seed: int, pos: int) -> int:
    """sample_topk_seeded for one row (values [V])."""
    v = topk_mask(values[None])[0].double().numpy()
    g = gumbel_row(seed, pos, v.shape[0])
    return int(np.argmax(v + g))


CFG_AR = 1.5


def c0_guided(cond: Tensor, uncond: Tensor) -> Tensor:
    guided = uncond + (cond - uncond) * CFG_AR
    thr = torch.topk(cond, TOP_K, dim=-1).values[..., -1, None]
    return guided.masked_fill(cond < thr, -float("inf"))


# ---------------------------------------------------------------- weights
def load_safetensors_keys(dirpath: Path, keys_pred, index_name="model.safetensors.index.json"):
    from safetensors import safe_open
    idx = json.load(open(dirpath / index_name))["weight_map"]
    files = sorted({f for k, f in idx.items() if keys_pred(k)})
    out = {}
    for f in files:
        with safe_open(str(dirpath / f), framework="pt") as sf:
            for k in sf.keys():
                if keys_pred(k):
                    out[k] = sf.get_tensor(k)
    return out


def rms(x: Tensor, w: Tensor, eps=1e-6) -> Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def lin(x: Tensor, w: Tensor) -> Tensor:
    return F.linear(x.float(), w if w.dtype == torch.float32 else w.float())


class Backbone:
    """Qwen3 decoder, bf16 weights, fp32 activations and matmuls. KV cache per row (fp32)."""

    def __init__(self, dtype=torch.bfloat16):
        cfg = json.load(open(ROOT / "language_model/config.json"))
        self.cfg = cfg
        self.L = cfg["num_hidden_layers"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.theta = cfg["rope_parameters"]["rope_theta"]
        self.w = load_safetensors_keys(ROOT / "language_model", lambda k: True)
        for k in list(self.w):      # fp32 resident (bf16 values, exact): no per-call upcast
            if k not in ("model.embed_tokens.weight", "lm_head.weight"):
                self.w[k] = self.w[k].float()
        c0_ids = torch.cat([torch.tensor([SPECIAL["<|audio_end|>"]]),
                            torch.arange(AUDIO_CODE_OFFSET, AUDIO_CODE_OFFSET + C0_VOCAB)])
        self.c0_ids = c0_ids
        self.lm_c0 = self.w.pop("lm_head.weight")[c0_ids].float().contiguous()   # [16385, 4096] (bf16 values)
        self.k_cache = [None] * self.L
        self.v_cache = [None] * self.L
        inv = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd))
        self.inv_freq = inv

    def embed(self, ids: Tensor) -> Tensor:
        return self.w["model.embed_tokens.weight"][ids].float()

    def rope(self, pos: Tensor):
        f = pos.double()[:, None] * self.inv_freq[None]
        emb = torch.cat([f, f], -1)
        return emb.cos().float(), emb.sin().float()

    @staticmethod
    def rot(x):
        a, b = x.chunk(2, -1)
        return torch.cat([-b, a], -1)

    def forward(self, x: Tensor, start: int, layer_dump: list | None = None) -> Tensor:
        """x [B, S, 4096] fp32 embeddings at positions start..start+S-1 -> normed hidden [B, S, 4096]."""
        B, S, H = x.shape
        pos = torch.arange(start, start + S)
        cos, sin = self.rope(pos)
        mask = None
        if S > 1:
            T = start + S
            mask = torch.full((S, T), float("-inf"))
            mask = torch.triu(mask, diagonal=start + 1)
        for i in range(self.L):
            p = f"model.layers.{i}."
            h = rms(x, self.w[p + "input_layernorm.weight"])
            q = lin(h, self.w[p + "self_attn.q_proj.weight"]).view(B, S, self.nh, self.hd)
            k = lin(h, self.w[p + "self_attn.k_proj.weight"]).view(B, S, self.nkv, self.hd)
            v = lin(h, self.w[p + "self_attn.v_proj.weight"]).view(B, S, self.nkv, self.hd)
            q = rms(q, self.w[p + "self_attn.q_norm.weight"])
            k = rms(k, self.w[p + "self_attn.k_norm.weight"])
            q = q * cos[None, :, None] + self.rot(q) * sin[None, :, None]
            k = k * cos[None, :, None] + self.rot(k) * sin[None, :, None]
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if self.k_cache[i] is None:
                self.k_cache[i], self.v_cache[i] = k, v
            else:
                self.k_cache[i] = torch.cat([self.k_cache[i], k], 2)
                self.v_cache[i] = torch.cat([self.v_cache[i], v], 2)
            K = self.k_cache[i].repeat_interleave(self.nh // self.nkv, 1)
            V = self.v_cache[i].repeat_interleave(self.nh // self.nkv, 1)
            a = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
            a = a.transpose(1, 2).reshape(B, S, self.nh * self.hd)
            x = x + lin(a, self.w[p + "self_attn.o_proj.weight"])
            h = rms(x, self.w[p + "post_attention_layernorm.weight"])
            g = lin(h, self.w[p + "mlp.gate_proj.weight"])
            u = lin(h, self.w[p + "mlp.up_proj.weight"])
            x = x + lin(F.silu(g) * u, self.w[p + "mlp.down_proj.weight"])
            if layer_dump is not None:
                layer_dump.append(x[:, -1].clone())
        return rms(x, self.w["model.norm.weight"])

    def c0_logits(self, hidden_last: Tensor) -> Tensor:
        return lin(hidden_last, self.lm_c0)   # [B, 16385] fp32: col 0 = stop, col c+1 = code c


class Depth:
    """RVQ depth decoder + audio extra embedding (from qwen_7B/qwen_7B)."""

    def __init__(self):
        pre = ("model.audio_extra_embedding", "model.audio_decoder.")
        self.w = {k: v.float() for k, v in load_safetensors_keys(ROOT / "qwen_7B/qwen_7B", lambda k: k.startswith(pre)).items()}
        cfg = json.load(open(ROOT / "qwen_7B/qwen_7B/config.json"))
        self.nl, self.nh = cfg["decoder_num_layers"], cfg["decoder_num_heads"]
        self.V = cfg["audio_vocab_size"]
        p = "model.audio_decoder."
        self.p = p

    def proj(self, x):
        return lin(x, self.w[self.p + "projection.weight"])

    def extra(self, codes_1_7: Tensor) -> Tensor:
        """codes [7] (c1..c7) -> sum of the 7 embeddings [4096] fp32."""
        idx = codes_1_7 + torch.arange(7) * self.V
        return self.w["model.audio_extra_embedding.weight"][idx].float().sum(0)

    def extra_one(self, code: Tensor, index: int) -> Tensor:
        return self.w["model.audio_extra_embedding.weight"][code + (index - 1) * self.V].float()

    def forward(self, seq: Tensor) -> Tensor:
        p = self.p
        B, S, H = seq.shape
        x = seq + self.w[p + "pos_embedding.weight"][:S].float()[None]
        hd = H // self.nh
        for i in range(self.nl):
            lp = f"{p}layers.{i}."
            h = rms(x, self.w[lp + "input_layernorm.weight"])
            q = lin(h, self.w[lp + "self_attn.q_proj.weight"]).view(B, S, self.nh, hd).transpose(1, 2)
            k = lin(h, self.w[lp + "self_attn.k_proj.weight"]).view(B, S, self.nh, hd).transpose(1, 2)
            v = lin(h, self.w[lp + "self_attn.v_proj.weight"]).view(B, S, self.nh, hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(B, S, H)
            x = x + lin(a, self.w[lp + "self_attn.o_proj.weight"])
            h = rms(x, self.w[lp + "post_attention_layernorm.weight"])
            x = x + lin(F.silu(lin(h, self.w[lp + "mlp.gate_proj.weight"])) * lin(h, self.w[lp + "mlp.up_proj.weight"]),
                        self.w[lp + "mlp.down_proj.weight"])
        return rms(x, self.w[p + "norm.weight"])

    def head(self, out: Tensor, index: int) -> Tensor:
        return lin(out, self.w[f"{self.p}audio_heads.{index - 1}.weight"])


# ---------------------------------------------------------------- acoustic (dit.py / dav.py, CUDA bits removed)
class FourierFeatures(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(o // 2, i))

    def forward(self, v):
        f = 2.0 * math.pi * v @ self.weight.T
        return torch.cat((f.cos(), f.sin()), -1)


class LayerNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.register_buffer("beta", torch.zeros(d))

    def forward(self, x):
        return F.layer_norm(x, (x.shape[-1],), self.gamma, self.beta)


def rotate_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def apply_rope(x, c, s):
    r = c.shape[-1]
    xr = x[..., :r]
    c, s = c[-x.shape[-2]:], s[-x.shape[-2]:]
    return torch.cat((xr * c + rotate_half(xr) * s, x[..., r:]), -1)


class Attention(nn.Module):
    def __init__(self, dim, dh):
        super().__init__()
        self.nh, self.dh = dim // dh, dh
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, c, s):
        B, S, D = x.shape
        q, k, v = self.to_qkv(x).chunk(3, -1)
        q, k, v = (t.reshape(B, S, self.nh, self.dh).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, c, s), apply_rope(k, c, s)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(o.transpose(1, 2).reshape(B, S, D))


class GLU(nn.Module):
    def __init__(self, d, inner):
        super().__init__()
        self.act = nn.SiLU()
        self.proj = nn.Linear(d, inner * 2)

    def forward(self, x):
        v, g = self.proj(x).chunk(2, -1)
        return v * self.act(g)


class FeedForward(nn.Module):
    def __init__(self, d, inner):
        super().__init__()
        self.ff = nn.Sequential(GLU(d, inner), nn.Identity(), nn.Linear(inner, d))

    def forward(self, x):
        return self.ff(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_norm = LayerNorm(2048)
        self.self_attn = Attention(2048, 64)
        self.ff_norm = LayerNorm(2048)
        self.ff = FeedForward(2048, 8192)

    def forward(self, x, c, s):
        x = x + self.self_attn(self.pre_norm(x), c, s)
        return x + self.ff(self.ff_norm(x))


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)))


class ContinuousTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project_in = nn.Linear(2304, 2048, bias=False)
        self.project_out = nn.Linear(2048, 128, bias=False)
        self.rotary_pos_emb = RotaryEmbedding(32)
        self.layers = nn.ModuleList([Block() for _ in range(36)])

    def rope(self, n):
        t = torch.arange(n, dtype=torch.float32)
        f = torch.einsum("i,j->ij", t, self.rotary_pos_emb.inv_freq)
        f = torch.cat((f, f), -1)
        return f.cos(), f.sin()

    def forward(self, x, temb):
        x = self.project_in(x)
        x = torch.cat((temb.unsqueeze(1), x), 1)
        c, s = self.rope(x.shape[1])
        for layer in self.layers:
            x = layer(x, c, s)
        return self.project_out(x[:, 1:])


class DiffusionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = ContinuousTransformer()
        self.timestep_features = FourierFeatures(1, 256)
        self.to_timestep_embed = nn.Sequential(nn.Linear(256, 2048), nn.SiLU(), nn.Linear(2048, 2048))
        self.preprocess_conv = nn.Conv1d(2304, 2304, 1, bias=False)
        self.postprocess_conv = nn.Conv1d(128, 128, 1, bias=False)

    def forward(self, x, t, align):
        full = torch.cat((x, torch.zeros_like(x), align), 1)
        full = self.preprocess_conv(full) + full
        temb = self.to_timestep_embed(self.timestep_features(t[:, None]))
        out = self.transformer(full.transpose(1, 2), temb).transpose(1, 2)
        return self.postprocess_conv(out) + out


class DIT(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent_conditioners = nn.Sequential(nn.Conv1d(4096, 2048, kernel_size=3, padding=1))
        self.diffusion_transformer = DiffusionTransformer()
        self.cond_layer_logits = nn.Parameter(torch.empty(8))
        self.cond_layer_scale = nn.Parameter(torch.empty(1))

    @staticmethod
    def mel_len(frames):
        return max(1, int(frames * 44100 / 24000 * 960 / 512))

    def aligned_condition(self, hidden):     # hidden [1, T, 32768]
        h = hidden.transpose(1, 2)
        b, _, T = h.shape
        h = h.reshape(b, 8, 4096, T)
        w = torch.softmax(self.cond_layer_logits, 0).to(h.dtype)
        h = torch.einsum("blht,l->bht", h, w)
        h = self.cond_layer_scale.to(h.dtype) * h
        a = self.latent_conditioners(h)
        return F.interpolate(a, size=self.mel_len(T), mode="nearest")

    def solve(self, align, *, generator, initial_latent=None, initial_condition=None, steps=30, cfg=1.7, dump=None):
        L = align.shape[-1]
        x = torch.randn((align.shape[0], 128, L), dtype=align.dtype, generator=generator)
        if dump is not None:
            dump["noise"] = x.clone()
        left, lat_p, noise_p = 0, None, None
        if initial_latent is not None:
            left = min(initial_latent.shape[-1], L)
            if left > 0:
                lat_p = initial_latent[..., :left].to(x)
                noise_p = x[..., :left].clone()
                if initial_condition is not None:
                    align[..., :left] = initial_condition[..., :left].to(align)
        dt = 1.0 / steps
        cond_cfg = torch.zeros((2, *align.shape[1:]), dtype=align.dtype)
        cond_cfg[0].copy_(align[0])
        if dump is not None:
            dump["cond_cfg0"] = cond_cfg[0].clone()
            dump["x"], dump["v"] = [], []
        for step in range(steps):
            t = torch.full((x.shape[0],), step / steps, dtype=x.dtype)
            if left and lat_p is not None:
                x[..., :left] = (1.0 - (1.0 - 1e-6) * t[0]) * noise_p + t[0] * lat_p
            d = self.diffusion_transformer(x.expand(2, -1, -1), t.expand(2), cond_cfg)
            d = cfg * d[:1] + (1.0 - cfg) * d[1:2]
            if dump is not None:
                dump["x"].append(x.clone())
                dump["v"].append(d.clone())
            x = x + dt * d
        if left and lat_p is not None:
            x[..., :left] = lat_p
        return x


def snake(x, alpha):
    s = x.shape
    f = x.reshape(s[0], s[1], -1)
    f = f + (alpha + 1e-9).reciprocal() * torch.sin(alpha * f).pow(2)
    return f.reshape(s)


class Snake1d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, c, 1))

    def forward(self, x):
        return snake(x, self.alpha)


WN = nn.utils.weight_norm


class ResidualUnit(nn.Module):
    def __init__(self, dim, dil):
        super().__init__()
        pad = (7 - 1) * dil // 2
        self.block = nn.Sequential(Snake1d(dim), WN(nn.Conv1d(dim, dim, 7, dilation=dil, padding=pad)),
                                   Snake1d(dim), WN(nn.Conv1d(dim, dim, 1)))

    def forward(self, x):
        y = self.block(x)
        if y.shape[-1] != x.shape[-1]:
            p = (x.shape[-1] - y.shape[-1]) // 2
            x = x[..., p:x.shape[-1] - p]
        return x + y


class DecBlock(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.block = nn.Sequential(Snake1d(i), WN(nn.ConvTranspose1d(i, o, 2 * s, stride=s, padding=math.ceil(s / 2))),
                                   ResidualUnit(o, 1), ResidualUnit(o, 3), ResidualUnit(o, 9))

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [WN(nn.Conv1d(1024, 1536, 7, padding=3))]
        ch = 1536
        for i, s in enumerate((8, 8, 4, 2)):
            layers.append(DecBlock(ch // 2 ** i, ch // 2 ** (i + 1), s))
        od = ch // 16
        layers += [Snake1d(od), WN(nn.Conv1d(od, 1, 7, padding=3)), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class DAV(nn.Module):
    def __init__(self):
        super().__init__()
        self.dec_in_proj = nn.Conv1d(64, 1024, 1)
        self.decoder = Decoder()

    def forward(self, latent):
        b, _, T = latent.shape
        return self.decoder(self.dec_in_proj(latent.reshape(b * 2, 64, T))).reshape(b, 2, -1)


def remove_weight_norm(m):
    n = 0
    for c in m.modules():
        try:
            nn.utils.remove_weight_norm(c)
            n += 1
        except (ValueError, RuntimeError):
            pass
    return n


def load_torch_state(path):
    st = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if isinstance(st, dict) and isinstance(st.get("state_dict"), dict):
        st = st["state_dict"]
    return st


def build_dit():
    st = load_torch_state(ROOT / "flowmatching_vae.pth")
    with torch.device("meta"):
        m = DIT()
    m.load_state_dict(st, strict=True, assign=True)
    return m.float().eval()


def build_dav():
    st = load_torch_state(ROOT / "dav.pth")
    st = {k: v for k, v in st.items() if k.startswith(("dec_in_proj.", "decoder."))}
    with torch.device("meta"):
        m = DAV()
    m.load_state_dict(st, strict=True, assign=True)
    m = m.float().eval()
    remove_weight_norm(m)
    return m


# ---------------------------------------------------------------- chunking (chunking.py)
CHUNK, HOP = 200, 100
WIN_MEL, BLEND = 344, 86


def chunk_windows(frames):
    if frames <= CHUNK:
        return [(0, 0, frames, True, True)]
    out, i, s = [], 0, 0
    while s < frames:
        e = min(s + CHUNK, frames)
        out.append((i, s, e, i == 0, e >= frames))
        if e >= frames:
            break
        i += 1
        s += HOP
    return out


def crop_bounds(first, last):
    left = 0 if first else BLEND * 512
    right = 0 if last else (WIN_MEL - BLEND) * 512
    return left, right


# ---------------------------------------------------------------- resample (torchaudio sinc_interp_hann defaults)
def resample(wave: Tensor, orig=44100, new=32000, width=6, rolloff=0.99) -> Tensor:
    g = math.gcd(orig, new)
    orig, new = orig // g, new // g
    base = min(orig, new) * rolloff
    wwidth = math.ceil(width * orig / base)
    idx = torch.arange(-wwidth, wwidth + orig, dtype=torch.float64)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=torch.float64)[:, None, None] / new + idx
    t *= base
    t = t.clamp_(-width, width)
    window = torch.cos(t * math.pi / width / 2) ** 2
    t *= math.pi
    scale = base / orig
    kern = torch.where(t == 0, torch.tensor(1.0, dtype=torch.float64), t.sin() / t)
    kern = (kern * window * scale).float()
    shape = wave.size()
    w = wave.reshape(-1, shape[-1])
    n, L = w.shape
    w = F.pad(w, (wwidth, wwidth + orig))
    res = F.conv1d(w[:, None], kern, stride=orig)
    res = res.transpose(1, 2).reshape(n, -1)
    tl = int(math.ceil(new * L / orig))
    return res[..., :tl].reshape(tuple(shape[:-1]) + (tl,))
