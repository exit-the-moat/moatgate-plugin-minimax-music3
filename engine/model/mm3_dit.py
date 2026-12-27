# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Music3 flow-matching DiT (36 x 2048, 32 heads x 64, partial RoPE 32) on one p150a. Ep6, worker mm3.

Token-major layout [2 (CFG rows), 1, NP, C], NP = 704 (689 latents + the timestep token, padded to a tile multiple;
pad keys are masked in attention). Linear pieces around the transformer are folded on the host in fp32:
  tokens = x_tok @ Mx^T + C_window (+ temb_step on row 0),  Mx/Ma = project_in (I + preprocess_conv)
  d      = h @ Q^T,  Q = (I + postprocess_conv) project_out
and the timestep embedding of each of the 30 steps is a constant table (t = step / 30).
"""
from __future__ import annotations

import math
import os

import torch
import ttnn

import mm3_tt as T
import mm3_kern as K
from mm3_tt import BF16, FP32, TILE, DRAM, to_dev, ckc, wget

NREAL = 690          # timestep token + 689 latents (200-frame window)
V2 = os.environ.get("MM3_DIT_V", "2") == "2"
DIT_NP = int(os.environ.get("MM3_NP", "704"))     # token rows per window (690 real)
# full windows: SDPA on q/k/v viewed with logical length 690 -> the kernel masks the padded keys itself (no mask
# tensor: 303 -> 130 us per block); the shorter last window keeps the mask tensor (its own step traces)
ROPE_KERNEL = os.environ.get("MM3_ROPE_KERNEL", "1") == "1"
SDPA_LOGICAL = os.environ.get("MM3_SDPA_LOGICAL", "1") == "1"
SDPA_CH = (256, 256) if (DIT_NP % 256 == 0 or SDPA_LOGICAL) else (64, 352)
GLU_BFP8 = os.environ.get("MM3_GLU_BFP8", "1") == "1"     # GLU activations (gate, value, product) in BFP8
BFP8_ACT = ttnn.bfloat8_b
# per head: rotated pairs (i, i+16), i < 16, moved to (j, j+32) so the HF rotate-half op over 64 dims applies
PERM = list(range(0, 16)) + list(range(32, 48)) + list(range(16, 32)) + list(range(48, 64))


def perm_qk(w):                 # w [6144, 2048] (out, in): permute q and k head dims
    w = w.clone()
    for part in (0, 1):
        blk = w[part * 2048:(part + 1) * 2048].view(32, 64, 2048)
        w[part * 2048:(part + 1) * 2048] = blk[:, PERM].reshape(2048, 2048)
    return w


def mm2d(M, K, N, grid=(11, 10), fp32acc=True, ibw_max=8):
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    gx, gy = grid
    pcm, pcn = -(-Mt // gy), -(-Nt // gx)
    lim = 4 if fp32acc else 8
    sbw = next(w for w in (8, 4, 2, 1) if pcn % w == 0 and w <= lim)
    sbh = next(h for h in (2, 1) if pcm % h == 0 and h * sbw <= lim)
    ibw = next(b for b in (8, 4, 2, 1) if Kt % b == 0 and b <= ibw_max)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                                                           in0_block_w=ibw, out_subblock_h=sbh, out_subblock_w=sbw,
                                                           per_core_M=pcm, per_core_N=pcn, transpose_mcast=False,
                                                           fused_activation=None)


def npad(n):
    return (n + 31) // 32 * 32


def load_dit_state():
    st = torch.load(str(T.ROOT / "flowmatching_vae.pth"), map_location="cpu", weights_only=True, mmap=True)
    if isinstance(st, dict) and isinstance(st.get("state_dict"), dict):
        st = st["state_dict"]
    return st


def temb_table(st, steps=30):
    W = st["diffusion_transformer.timestep_features.weight"].double()            # [128, 1]
    l1w, l1b = st["diffusion_transformer.to_timestep_embed.0.weight"].double(), st["diffusion_transformer.to_timestep_embed.0.bias"].double()
    l2w, l2b = st["diffusion_transformer.to_timestep_embed.2.weight"].double(), st["diffusion_transformer.to_timestep_embed.2.bias"].double()
    out = []
    for s in range(steps):
        t = torch.tensor([[float(torch.tensor(s / steps, dtype=torch.float32))]], dtype=torch.float64)
        f = 2.0 * math.pi * t @ W.T
        ff = torch.cat((f.cos(), f.sin()), -1)
        h = torch.nn.functional.silu(ff @ l1w.T + l1b)
        out.append((h @ l2w.T + l2b)[0])
    return torch.stack(out).float()                                                 # [steps, 2048]


class TTDiT:
    def __init__(self, dev, st=None, steps=30, log=print):
        st = st or load_dit_state()
        self.dev, self.steps = dev, steps
        g = lambda k: st[k].float()
        p = "diffusion_transformer."
        Wpre = g(p + "preprocess_conv.weight")[:, :, 0]                             # [2304, 2304]
        Pin = g(p + "transformer.project_in.weight")                                 # [2048, 2304]
        Mf = Pin.double() @ (torch.eye(2304, dtype=torch.float64) + Wpre.double())
        self.Mx = Mf[:, :128].float()                                                # [2048, 128]
        self.Ma = Mf[:, 256:].float()                                                # [2048, 2048]
        Wpost = g(p + "postprocess_conv.weight")[:, :, 0]
        Pout = g(p + "transformer.project_out.weight")                               # [128, 2048]
        self.Q = ((torch.eye(128, dtype=torch.float64) + Wpost.double()) @ Pout.double()).float()
        self.temb = temb_table(st, steps)
        self.cond_w = torch.softmax(g("cond_layer_logits"), 0)
        self.cond_scale = g("cond_layer_scale")
        self.lc_w, self.lc_b = g("latent_conditioners.0.weight"), g("latent_conditioners.0.bias")
        # card tensors
        self.wx_aug = []                                     # per step [160, 2048]: Mx^T rows + temb row (row 128)
        for s in range(steps):
            w = torch.zeros(160, 2048)
            w[:128] = self.Mx.T
            w[128] = self.temb[s]
            self.wx_aug.append(to_dev(w.to(torch.bfloat16), dev))
        self.wma = wget(dev, "dit.ma", lambda: self.Ma.T.to(torch.bfloat16), BF16)       # once per window; BF16
        self.wq = to_dev(self.Q.T.to(torch.bfloat16), dev)                           # [2048, 128]
        self.L = []
        lp = p + "transformer.layers."
        wdt = T.WDT
        for i in range(36):
            q = f"{lp}{i}."
            n = f"dit.{i}."
            ff = lambda q=q: (g(q + "ff.ff.0.proj.weight"), g(q + "ff.ff.0.proj.bias"))  # noqa: E731
            gam = lambda k: g(k).reshape(1, 1, -1, 32).to(torch.bfloat16)  # noqa: E731
            self.L.append(dict(
                g1=wget(dev, n + "g1", lambda q=q: gam(q + "pre_norm.gamma"), BF16, ttnn.ROW_MAJOR_LAYOUT),
                g2=wget(dev, n + "g2", lambda q=q: gam(q + "ff_norm.gamma"), BF16, ttnn.ROW_MAJOR_LAYOUT),
                qkv=(wget(dev, n + "qkvp", lambda q=q: perm_qk(g(q + "self_attn.to_qkv.weight")).T.to(torch.bfloat16), wdt) if V2 else
                     wget(dev, n + "qkv", lambda q=q: g(q + "self_attn.to_qkv.weight").T.to(torch.bfloat16), wdt)),
                o=wget(dev, n + "o", lambda q=q: g(q + "self_attn.to_out.weight").T.to(torch.bfloat16), wdt),
                wv=wget(dev, n + "wv", lambda ff=ff: ff()[0][:8192].T.to(torch.bfloat16), wdt),
                bv=wget(dev, n + "bv", lambda ff=ff: ff()[1][:8192].reshape(1, -1).to(torch.bfloat16), BF16),
                wg=wget(dev, n + "wg", lambda ff=ff: ff()[0][8192:].T.to(torch.bfloat16), wdt),
                bg=wget(dev, n + "bg", lambda ff=ff: ff()[1][8192:].reshape(1, -1).to(torch.bfloat16), BF16),
                wd=wget(dev, n + "wd", lambda q=q: g(q + "ff.ff.2.weight").T.to(torch.bfloat16), wdt),
                bd=wget(dev, n + "bd", lambda q=q: g(q + "ff.ff.2.bias").reshape(1, -1).to(torch.bfloat16), BF16),
            ))
            if i % 12 == 11:
                log(f"  dit layer {i}")
        # partial rope tables over the 64-dim head: dims 0..31 rotate (pairs i, i+16), 32..63 pass through
        inv = 1.0 / (10000 ** (torch.arange(0, 32, 2).float() / 32))
        NP = DIT_NP
        tpos = torch.arange(NP, dtype=torch.float32)
        fr = torch.einsum("i,j->ij", tpos, inv)
        fr = torch.cat((fr, fr), -1)                                                 # [NP, 32]
        cos = torch.ones(NP, 64); sin = torch.zeros(NP, 64)
        cos[:, :32] = fr.cos(); sin[:, :32] = fr.sin()
        self.cos = to_dev(cos[None, None].to(torch.bfloat16), dev)
        self.sin = to_dev(sin[None, None].to(torch.bfloat16), dev)
        R = torch.zeros(64, 64)                                                      # x @ R = rotate_half on dims 0..31
        for i in range(16):
            R[i + 16, i] = -1.0
            R[i, i + 16] = 1.0
        self.rotm = to_dev(R.to(torch.bfloat16), dev)
        cp = torch.ones(NP, 64); sp = torch.zeros(NP, 64)
        cp[:, 0:16] = fr[:, :16].cos(); cp[:, 32:48] = fr[:, 16:].cos()
        sp[:, 0:16] = fr[:, :16].sin(); sp[:, 32:48] = fr[:, 16:].sin()
        self.cosp = to_dev(cp[None, None].to(torch.bfloat16), dev)
        self.sinp = to_dev(sp[None, None].to(torch.bfloat16), dev)
        fp32acc = os.environ.get("MM3_DIT_FP32ACC", "1") == "1"
        self.ckm = ckc(dev, getattr(ttnn.MathFidelity, os.environ.get("MM3_DIT_FID", "LoFi")), fp32acc)
        M2 = 2 * NP
        ib = 8 if T.WDT == T.BFP8 else 2           # BF16 weight blocks take twice the L1
        self.pc = {"qkv": mm2d(M2, 2048, 6144, fp32acc=fp32acc, ibw_max=ib), "o": mm2d(M2, 2048, 2048, fp32acc=fp32acc, ibw_max=ib),
                   "ff": mm2d(M2, 2048, 8192, fp32acc=fp32acc, ibw_max=ib), "down": mm2d(M2, 8192, 2048, fp32acc=fp32acc, ibw_max=ib)}
        self.sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
                                              q_chunk_size=SDPA_CH[0], k_chunk_size=SDPA_CH[1], exp_approx_mode=False)
        self.sdpa_pc_m = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
                                                q_chunk_size=64 if NP % 256 else 256, k_chunk_size=352 if NP % 256 else 256,
                                                exp_approx_mode=False)
        self.ck_sdpa = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                              fp32_dest_acc_en=os.environ.get("MM3_SDPA_FP32", "0") == "1",
                                                              packer_l1_acc=True,
                                                              math_approx_mode=os.environ.get("MM3_SDPA_APPROX", "1") == "1")
        self.ck = ckc(dev, ttnn.MathFidelity.HiFi2, True)
        self.ck4 = ckc(dev, ttnn.MathFidelity.HiFi4, True)
        self.NP = NP

    # ------------------------------------------------------------ host-side condition (M1 fallback)
    def condition_host(self, hidden):            # hidden [T, 32768] fp32 -> align [2048, L]
        Tn = hidden.shape[0]
        h = hidden.T.reshape(8, 4096, Tn)
        m = torch.einsum("lht,l->ht", h, self.cond_w) * self.cond_scale
        a = torch.nn.functional.conv1d(m[None], self.lc_w, self.lc_b, padding=1)    # [1, 2048, T]
        L = max(1, int(Tn * 44100 / 24000 * 960 / 512))
        return torch.nn.functional.interpolate(a, size=L, mode="nearest")[0]

    def window_consts(self, align, NP):
        """align [2048, L] fp32 (host) -> C [2,1,NP,2048] on card (row 0 cond = Ma align at token rows 1..L, row 1 = 0)."""
        L = align.shape[1]
        al = torch.zeros(1, 1, NP, 2048)
        al[0, 0, 1:L + 1] = align.T
        a_tt = to_dev(al.to(torch.bfloat16), self.dev)
        c0 = ttnn.linear(a_tt, self.wma, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck4)
        ttnn.deallocate(a_tt)
        z = ttnn.zeros_like(c0)
        C = ttnn.concat([c0, z], dim=0)
        ttnn.deallocate(c0); ttnn.deallocate(z)
        mask = torch.zeros(1, 1, NP, NP)
        mask[..., L + 1:] = -1e9
        self.mask = to_dev(mask.to(torch.bfloat16), self.dev)
        return C

    def _lin(self, x, w, key, bias=None, dtype=BF16):
        """[2,1,NP,K] -> [2,1,NP,N] with the 2D multicast config (rows of both CFG copies as one M)."""
        sh = x.shape
        x2 = ttnn.reshape(x, (1, 1, sh[0] * sh[2], sh[3]))
        y = ttnn.linear(x2, w, bias=bias, program_config=self.pc[key], dtype=dtype, memory_config=DRAM,
                        compute_kernel_config=self.ckm)
        return ttnn.reshape(y, (sh[0], 1, sh[2], y.shape[-1]))

    def block(self, x, w):
        if V2:
            return self.block2(x, w)
        h = ttnn.layer_norm(x, epsilon=1e-5, weight=w["g1"], compute_kernel_config=self.ck4)
        qkv = ttnn.linear(h, w["qkv"], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)
        ttnn.deallocate(h)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=32, num_kv_heads=32, transpose_k_heads=False,
                                                         memory_config=DRAM)
        ttnn.deallocate(qkv)
        qs = []
        for t in (q, k):
            r = ttnn.matmul(t, self.rotm, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck4)
            a1 = ttnn.multiply(t, self.cos, memory_config=DRAM)
            a2 = ttnn.multiply(r, self.sin, memory_config=DRAM)
            ttnn.deallocate(r); ttnn.deallocate(t)
            qs.append(ttnn.add(a1, a2, memory_config=DRAM))
            ttnn.deallocate(a1); ttnn.deallocate(a2)
        a = ttnn.transformer.scaled_dot_product_attention(qs[0], qs[1], v, attn_mask=self.mask, is_causal=False,
                                                          scale=0.125, compute_kernel_config=self.ck4)
        ttnn.deallocate(qs[0]); ttnn.deallocate(qs[1]); ttnn.deallocate(v)
        ac = ttnn.experimental.nlp_concat_heads(a, memory_config=DRAM)
        ttnn.deallocate(a)
        o = ttnn.linear(ac, w["o"], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)
        ttnn.deallocate(ac)
        x1 = ttnn.add(x, o, memory_config=DRAM)
        ttnn.deallocate(o)
        h = ttnn.layer_norm(x1, epsilon=1e-5, weight=w["g2"], compute_kernel_config=self.ck4)
        gt = ttnn.linear(h, w["wg"], bias=w["bg"], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck,
                         activation="silu")
        vv = ttnn.linear(h, w["wv"], bias=w["bv"], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)
        ttnn.deallocate(h)
        gv = ttnn.multiply(vv, gt, memory_config=DRAM)
        ttnn.deallocate(gt); ttnn.deallocate(vv)
        d = ttnn.linear(gv, w["wd"], bias=w["bd"], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck)
        ttnn.deallocate(gv)
        x2 = ttnn.add(x1, d, memory_config=DRAM)
        ttnn.deallocate(d); ttnn.deallocate(x1)
        return x2

    def block2(self, x, w):
        h = ttnn.layer_norm(x, epsilon=1e-5, weight=w["g1"], compute_kernel_config=self.ck4)
        qkv = self._lin(h, w["qkv"], "qkv")
        ttnn.deallocate(h)
        if ROPE_KERNEL:      # fused head split + rope (kernels/rsplit_*.cpp): 255 -> 93 us per block
            qr, kr, v = K.rope_split(self.dev, qkv, self.cosp, self.sinp)
            ttnn.deallocate(qkv)
        else:
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=32, num_kv_heads=32, transpose_k_heads=False,
                                                             memory_config=DRAM)
            ttnn.deallocate(qkv)
            qr = ttnn.experimental.rotary_embedding(q, self.cosp, self.sinp)
            kr = ttnn.experimental.rotary_embedding(k, self.cosp, self.sinp)
            ttnn.deallocate(q); ttnn.deallocate(k)
        if SDPA_LOGICAL and not getattr(self, "use_mask", False):
            NPp = qr.shape[2]
            lg = lambda t: ttnn.reshape(t, [2, 32, NREAL, 64], [2, 32, NPp, 64])  # noqa: E731
            a0 = ttnn.transformer.scaled_dot_product_attention(lg(qr), lg(kr), lg(v), is_causal=False, scale=0.125,
                                                               program_config=self.sdpa_pc, compute_kernel_config=self.ck_sdpa)
            a = ttnn.reshape(a0, [2, 32, NPp, 64], [2, 32, NPp, 64])
        else:
            a = ttnn.transformer.scaled_dot_product_attention(qr, kr, v, attn_mask=self.mask, is_causal=False, scale=0.125,
                                                              program_config=self.sdpa_pc_m, compute_kernel_config=self.ck_sdpa)
        ttnn.deallocate(qr); ttnn.deallocate(kr); ttnn.deallocate(v)
        ac = ttnn.experimental.nlp_concat_heads(a, memory_config=DRAM)
        ttnn.deallocate(a)
        o = self._lin(ac, w["o"], "o")
        ttnn.deallocate(ac)
        x1 = ttnn.add(x, o, memory_config=DRAM)
        ttnn.deallocate(o)
        h = ttnn.layer_norm(x1, epsilon=1e-5, weight=w["g2"], compute_kernel_config=self.ck4)
        gdt = BFP8_ACT if GLU_BFP8 else BF16
        gt = self._lin(h, w["wg"], "ff", w["bg"], gdt)
        vv = self._lin(h, w["wv"], "ff", w["bv"], gdt)
        ttnn.deallocate(h)
        gv = ttnn.multiply(vv, gt, input_tensor_b_activations=[ttnn.UnaryOpType.SILU], memory_config=DRAM, dtype=gdt)
        ttnn.deallocate(gt); ttnn.deallocate(vv)
        d = self._lin(gv, w["wd"], "down", w["bd"])
        ttnn.deallocate(gv)
        x2 = ttnn.add(x1, d, memory_config=DRAM)
        ttnn.deallocate(d); ttnn.deallocate(x1)
        return x2

    def velocity(self, x_aug, step, C):
        """x_aug [1,1,NP,160] (latents at rows 1..L in cols 0..127, col 128 = 1 at row 0) -> d [2,1,NP,128] fp32."""
        tok = ttnn.linear(x_aug, self.wx_aug[step], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck4)
        x = ttnn.add(C, tok, memory_config=DRAM)            # broadcast over the 2 CFG rows
        ttnn.deallocate(tok)
        for w in self.L:
            x = self.block(x, w)
        d = ttnn.linear(x, self.wq, dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ck4)
        ttnn.deallocate(x)
        return d

    def solve(self, align, noise, initial_latent=None, initial_condition=None, cfg=1.7, dump=None):
        """Host-driven Euler loop (M1): align [2048, L], noise [128, L] fp32 host -> latent [128, L] host fp32."""
        L = align.shape[1]
        NP = DIT_NP
        x = noise.clone()
        left = 0
        if initial_latent is not None:
            left = min(initial_latent.shape[-1], L)
            lat_p, noise_p = initial_latent[:, :left].clone(), x[:, :left].clone()
            if initial_condition is not None:
                align = align.clone()
                align[:, :left] = initial_condition[:, :left]
        C = self.window_consts(align, NP)
        dt = 1.0 / self.steps
        if dump is not None:
            dump["x"], dump["v"] = [], []
        for s in range(self.steps):
            t = s / self.steps
            if left:
                x[:, :left] = (1.0 - (1.0 - 1e-6) * t) * noise_p + t * lat_p
            xa = torch.zeros(1, 1, NP, 160)
            xa[0, 0, 1:L + 1, :128] = x.T
            xa[0, 0, 0, 128] = 1.0
            xt = to_dev(xa.to(torch.bfloat16), self.dev)
            d = self.velocity(xt, s, C)
            ttnn.deallocate(xt)
            dh = ttnn.to_torch(d).float()
            ttnn.deallocate(d)
            dc = cfg * dh[0, 0, 1:L + 1] + (1.0 - cfg) * dh[1, 0, 1:L + 1]            # [L, 128]
            if dump is not None:
                dump["x"].append(x.clone()); dump["v"].append(dc.T.clone())
            x = x + dt * dc.T
        if left:
            x[:, :left] = lat_p
        ttnn.deallocate(C)
        return x, align
