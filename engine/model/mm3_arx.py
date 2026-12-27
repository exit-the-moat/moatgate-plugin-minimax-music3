# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Music3 AR stage fully on one p150a, traced (Exit the Moat Ep6, worker mm3).

One trace per audio frame: c0 head -> CFG + top-50 + sglang's seeded Gumbel draw (noise rows from on-card tables) ->
7 depth passes (each: 4 layers, head, CFG, top-50, draw, embedding rows placed by one-hot matmuls) -> feedback
embedding -> the frame's 8-layer condition mix stored in an on-card frame buffer -> backbone decode of the feedback
(2 CFG rows) -> counters + 1. A second trace runs one prompt token (prefill as decode steps). Host per frame: one
execute_trace call; every 25 frames a read of the alive / frame counters.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import ttnn

import mm3_tt as T
import mm3_kern
from mm3_tt import BF16, FP32, BFP8, TILE, RM, DRAM, ckc, wget, wget_split, LazySafetensors

AUDIO_CODE_OFFSET = 151675
STOP = 151670
C0W = 17408          # 16,385 c0 columns padded to 17 x 1024 (two-stage top-k)
CFG = float(os.environ.get("MM3_CFG", "1.5"))   # AR text CFG (logits); the DiT CFG (1.7) is separate
MIX_LAST = os.environ.get("MM3_MIX_LAST", "1") == "1"
DEPTH_CFG_FOLD = os.environ.get("MM3_DEPTH_CFG_FOLD", "1" if T.TP > 1 else "0") == "1"
DEPTH_DRAW_KERNEL = os.environ.get("MM3_DEPTH_DRAW_KERNEL", "1") == "1"
THR64 = os.environ.get("MM3_THR64", "1") == "1"
DEPTH_HSPLIT = os.environ.get("MM3_DEPTH_HSPLIT", "1") == "1"
NOISE_CARD = os.environ.get("MM3_NOISE", "card") == "card"     # Gumbel noise hashed on the card (ring of 256 frames)
RING = 256


def cpu(t, dev, dtype=BF16, layout=TILE):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=DRAM)


class DepthLayer:
    def __init__(self, dev, w, i, wdt):
        p = f"model.audio_decoder.layers.{i}."
        n = f"dp.{i}."
        W = lambda k: w(p + k)  # noqa: E731
        TP = T.TP if dev is not None else 1
        self.TP, self.nh = TP, (T.DP_H // TP if TP > 1 else 16)
        if TP > 1:      # 16 / TP heads (256 dims) per card (TP=3: 6 incl. padding); column-parallel qkv / gate / up, row-parallel o / down
            HP = T.DP_H * 256
            ar_qkv = T.cols_heads([HP, HP, HP])
            self.wqkv = wget_split(dev, n + "qkv", lambda: torch.cat([W(f"self_attn.{c}_proj.weight") for c in "qkv"], 0).T,
                                   wdt, 1, lambda f: ar_qkv(torch.cat([T.pad_cols(f[:, j * 4096:(j + 1) * 4096], HP) for j in range(3)], 1)))
            self.wo = wget_split(dev, n + "o", lambda: W("self_attn.o_proj.weight").T, wdt, 0, lambda f: T.pad_rows(f, HP))
            self.wg = wget_split(dev, n + "gate", lambda: W("mlp.gate_proj.weight").T, wdt, 1, T.same)
            self.wu = wget_split(dev, n + "up", lambda: W("mlp.up_proj.weight").T, wdt, 1, T.same)
            self.wd = wget_split(dev, n + "down", lambda: W("mlp.down_proj.weight").T, wdt, 0, T.same)
        else:
            self.wqkv = wget(dev, n + "qkv", lambda: torch.cat([W(f"self_attn.{c}_proj.weight") for c in "qkv"], 0).T, wdt)
            self.wo = wget(dev, n + "o", lambda: W("self_attn.o_proj.weight").T, wdt)
            self.wg = wget(dev, n + "gate", lambda: W("mlp.gate_proj.weight").T, wdt)
            self.wu = wget(dev, n + "up", lambda: W("mlp.up_proj.weight").T, wdt)
            self.wd = wget(dev, n + "down", lambda: W("mlp.down_proj.weight").T, wdt)
        nw = lambda v: v.float().reshape(1, 1, -1, 32).to(torch.bfloat16)  # noqa: E731
        self.n_in = wget(dev, n + "n_in", lambda: nw(W("input_layernorm.weight")), BF16, RM)
        self.n_post = wget(dev, n + "n_post", lambda: nw(W("post_attention_layernorm.weight")), BF16, RM)
        self.dev = dev
        if dev is not None:
            import mm3_ds
            self.ck = ckc(dev, getattr(ttnn.MathFidelity, os.environ.get("MM3_DP_FID", "HiFi2")), True)
            self.ck4 = ckc(dev, ttnn.MathFidelity.HiFi4, True)
            self.lqkv = mm3_ds.DSLinear(dev, self.wqkv, 4096, 3 * self.nh * 256, 32, self.ck)
            tp = TP > 1         # per-card TP shapes: core counts from t_dstune (2048x4096 / 4096x3072 best on 8, 3072x4096 on 16)
            self.lo = mm3_ds.DSLinear(dev, self.wo, self.nh * 256, 4096, 32, self.ck, nc=8 if tp else None)
            self.lg = mm3_ds.DSLinear(dev, self.wg, 4096, 6144 // TP, 32, self.ck, nc=8 if tp else None)
            self.lu = mm3_ds.DSLinear(dev, self.wu, 4096, 6144 // TP, 32, self.ck, nc=8 if tp else None)
            self.ld = mm3_ds.DSLinear(dev, self.wd, 6144 // TP, 4096, 32, self.ck, nc=16 if tp else None)

    def _lin(self, l, x):
        return l(x)

    def __call__(self, x, mask):
        """x [1,1,32,4096]: rows 0..15 = the cond sequence's positions, 16..31 = the uncond one; mask = block-diagonal
        causal. With L1_RESID the residual stream, norms, linears and MLP stay width-sharded in L1."""
        l1 = T.L1_RESID
        MEM = T._rms_mem()
        xs = ttnn.to_memory_config(x, MEM) if l1 else x
        h = T.rms4096(self.dev, xs, self.n_in, self.ck4)
        if l1 and DEPTH_HSPLIT:     # head split kernel straight from the L1-sharded DS output (bit-exact; 35 -> 8 us on 12 cores)
            qkv = self.lqkv(h, out_mem=None)
            ttnn.deallocate(h)
            q, k, v = mm3_kern.head_split(self.dev, qkv, 1, self.nh, 256, ncores=12)
        else:
            qkv = self.lqkv(h) if not l1 else ttnn.to_memory_config(self.lqkv(h, out_mem=None), DRAM)
            ttnn.deallocate(h)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=self.nh, num_kv_heads=self.nh, transpose_k_heads=False,
                                                             memory_config=DRAM)
        ttnn.deallocate(qkv)
        a = ttnn.transformer.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, scale=1.0 / 16.0,
                                                          compute_kernel_config=self.ck4)
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
        if l1 and DEPTH_HSPLIT:     # concat heads = the same tile pages (one row tile): copied into the DS input layout
            ac = mm3_kern.page_copy(self.dev, a, [1, 1, 32, self.nh * 256], self.lo.amem, ncores=8)
        else:
            ac = ttnn.experimental.nlp_concat_heads(a, memory_config=DRAM)
        ttnn.deallocate(a)
        if self.TP > 1:
            op = self.lo(ac, out_mem=DRAM)
            o = T.allreduce(op)
            ttnn.deallocate(op)
        else:
            o = self.lo(ac, out_mem=None if l1 else DRAM)
        ttnn.deallocate(ac)
        x1 = ttnn.add(xs, o, memory_config=MEM if l1 else DRAM)
        ttnn.deallocate(o)
        if l1 and xs.buffer_address() != x.buffer_address():
            ttnn.deallocate(xs)
        h = T.rms4096(self.dev, x1, self.n_post, self.ck4)
        g = self.lg(h, out_mem=None if l1 else DRAM)
        u = self.lu(h, out_mem=None if l1 else DRAM)
        ttnn.deallocate(h)
        gu = ttnn.multiply(u, g, input_tensor_b_activations=[ttnn.UnaryOpType.SILU],
                           memory_config=g.memory_config() if l1 else DRAM)
        ttnn.deallocate(g); ttnn.deallocate(u)
        if self.TP > 1:
            dp = self.ld(gu, out_mem=DRAM)
            d = T.allreduce(dp)
            ttnn.deallocate(dp)
        else:
            d = self.ld(gu, out_mem=None if l1 else DRAM)
        ttnn.deallocate(gu)
        x2 = ttnn.add(x1, d, memory_config=MEM if l1 else DRAM)
        ttnn.deallocate(d); ttnn.deallocate(x1)
        return x2


def build_static(dev, wdt, log=print):
    """Weights + tables (cached). dev=None: only build the cache (the converter)."""
    lm = LazySafetensors(T.ROOT / "language_model")
    au = LazySafetensors(T.ROOT / "qwen_7B/qwen_7B")
    S = {}
    t0 = time.time()
    S["bb"] = []
    for i in range(36):
        S["bb"].append(T.TTBackboneLayer(dev, lm, i, max_seq=0, B=2, wdt=wdt) if dev is None else None)
        if dev is not None:
            S["bb"][-1] = i      # built later with the KV size
    S["n_out"] = wget(dev, "bb.n_out", lambda: lm("model.norm.weight").float().reshape(1, 1, -1, 32).to(torch.bfloat16), BF16, RM)

    def lmhead():
        c0_ids = torch.cat([torch.tensor([STOP]), torch.arange(AUDIO_CODE_OFFSET, AUDIO_CODE_OFFSET + 16384)])
        w = lm("lm_head.weight")[c0_ids].float()
        p = torch.zeros(C0W, 4096)
        p[: w.shape[0]] = w
        return p.T.to(torch.bfloat16)
    # BF16 heads: column-split over the TP cards (each output column computed as on one card), logits gathered
    hw = (lambda name, fn: wget_split(dev, name, fn, BF16, 1, T.same)) if (dev is not None and T.HEAD_SPLIT) else         (lambda name, fn: wget(dev, name, fn, BF16))
    S["lm"] = hw(f"bb.lm_c0_{C0W}", lmhead)                                                 # logits: kept BF16
    S["dp"] = [DepthLayer(dev, au, i, wdt) for i in range(4)]
    P = "model.audio_decoder."
    S["dp_n"] = wget(dev, "dp.n_out", lambda: au(P + "norm.weight").float().reshape(1, 1, -1, 32).to(torch.bfloat16), BF16, RM)
    S["wproj"] = hw("dp.proj", lambda: au(P + "projection.weight").T)  # 2 rows per frame; BF16

    def pos32():
        p = torch.zeros(32, 4096)
        pe = au(P + "pos_embedding.weight").float()
        p[:16] = pe; p[16:32] = pe
        return p[None, None].to(torch.bfloat16)
    S["pos64"] = wget(dev, "dp.pos32", pos32, BF16)
    S["heads"] = [hw(f"dp.head{i}", lambda i=i: au(P + f"audio_heads.{i}.weight").T) for i in range(7)]

    _proj = {}

    def projw():
        if "w" not in _proj:
            _proj["w"] = au(P + "projection.weight").float()
        return _proj["w"]

    def c0raw():
        e = lm("model.embed_tokens.weight")
        t = torch.zeros(C0W, 4096)
        t[1:16385] = e[AUDIO_CODE_OFFSET:AUDIO_CODE_OFFSET + 16384].float()
        return t
    _c0 = {}

    def c0r():
        if "t" not in _c0:
            _c0["t"] = c0raw()
        return _c0["t"]
    S["c0raw"] = wget(dev, "tbl.c0raw", lambda: c0r().to(torch.bfloat16), BF16, RM)            # embeddings: BF16
    S["c0proj"] = wget(dev, "tbl.c0proj", lambda: (c0r() @ projw().T).to(torch.bfloat16), BF16, RM)
    ex = {}

    def extra():
        if "t" not in ex:
            ex["t"] = au("model.audio_extra_embedding.weight").float()
        return ex["t"]
    S["xraw"] = [wget(dev, f"tbl.xraw{i}", lambda i=i: extra()[i * 1024:(i + 1) * 1024].to(torch.bfloat16), BF16, RM) for i in range(7)]
    S["xproj"] = [wget(dev, f"tbl.xproj{i}", lambda i=i: (extra()[i * 1024:(i + 1) * 1024] @ projw().T).to(torch.bfloat16), BF16, RM)
                  for i in range(7)]
    log(f"  AR static weights {time.time() - t0:.0f}s")
    return S, lm


def _murmur_rows(seed, pos, ncols):
    """sglang's murmur_hash32(seed, pos, col) for a vector of positions: [len(pos), ncols] (uint64 holding uint32)."""
    M32 = np.uint64(0xFFFFFFFF)
    rotl = lambda x, r: ((x << np.uint64(r)) | (x >> np.uint64(32 - r))) & M32  # noqa: E731

    def mix(h, k):
        k = (k * np.uint64(0xCC9E2D51)) & M32
        k = rotl(k, 15)
        k = (k * np.uint64(0x1B873593)) & M32
        h = h ^ k
        h = rotl(h, 13)
        return (h * np.uint64(5) + np.uint64(0xE6546B64)) & M32
    s = np.uint64(seed)
    h0 = mix(np.uint64(0), s & M32)
    h0 = mix(h0, (s >> np.uint64(32)) & M32)
    hp = mix(np.full(len(pos), h0, dtype=np.uint64), np.asarray(pos, dtype=np.uint64) & M32)     # [F]
    h = mix(hp[:, None], np.arange(ncols, dtype=np.uint64)[None, :])
    h = h ^ np.uint64(16)
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x85EBCA6B)) & M32
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xC2B2AE35)) & M32
    h ^= h >> np.uint64(16)
    return h


def _gumbel_rows(seed, pos, ncols):
    x = _murmur_rows(seed, pos, ncols).astype(np.float64) / float(0xFFFFFFFF)
    with np.errstate(divide="ignore"):
        x = np.log(x)
    np.clip(x, np.finfo(np.float64).min, -(2.0 ** -32), out=x)
    return (-np.log(-x)).astype(np.float32)


def gumbel_tables(sseed, nframes, chunk=512):
    """sglang multinomial_with_seed noise for frames 0..nframes-1 (vectorised), as bf16 hi + lo parts (~16 bits)."""
    from concurrent.futures import ThreadPoolExecutor
    g0 = np.zeros((nframes, C0W), dtype=np.float32)
    gd = np.zeros((7, nframes, 1024), dtype=np.float32)

    def work(f0):
        fr = np.arange(f0, min(nframes, f0 + chunk))
        g0[fr, :16385] = _gumbel_rows(sseed, 8 * fr, 16385)
        for i in range(1, 8):
            gd[i - 1, fr] = _gumbel_rows(sseed, 8 * fr + i, 1024)
    with ThreadPoolExecutor(int(os.environ.get("MM3_NOISE_THREADS", "8"))) as ex:
        list(ex.map(work, range(0, nframes, chunk)))
    g0 = torch.from_numpy(g0); gd = torch.from_numpy(gd)
    hi0 = g0.to(torch.bfloat16); lo0 = (g0 - hi0.float()).to(torch.bfloat16)
    hid = gd.to(torch.bfloat16); lod = (gd - hid.float()).to(torch.bfloat16)
    return hi0, lo0, hid, lod


class MusicAR:
    def __init__(self, dev, max_seq, nframes_max, cond_w, wdt=None, log=print):
        wdt = wdt or T.WDT
        self.dev, self.log = dev, log
        S, lm = build_static(dev, wdt, log)
        self.S = S
        t0 = time.time()
        self.layers = [T.TTBackboneLayer(dev, lm, i, max_seq, 2, wdt) for i in range(36)]
        log(f"  backbone {time.time() - t0:.0f}s")
        self.embed = lm("model.embed_tokens.weight")            # host bf16 (prompt tokens only)
        self.rope = T.rope_setup(dev, 2, max_seq)
        self.trans = self.rope.get_both_trans_mats()["decode"]
        self.ck4 = ckc(dev, ttnn.MathFidelity.HiFi4, True)
        self.max_seq, self.NF = max_seq, nframes_max
        # constants
        # depth sequences packed in one 32-row tile: cond positions at rows 0..15, uncond at 16..31
        A0 = torch.zeros(1, 1, 32, 2); A0[0, 0, 0, 0] = 1; A0[0, 0, 16, 1] = 1
        self.A0 = cpu(A0, dev)
        self.Q = []
        for r in range(8):
            q = torch.zeros(1, 1, 32, 1); q[0, 0, r, 0] = 1; q[0, 0, 16 + r, 0] = 1
            self.Q.append(cpu(q, dev))
        self.Sel = []
        for i in range(8):
            s = torch.zeros(1, 1, 2, 32); s[0, 0, 0, i] = 1; s[0, 0, 1, 16 + i] = 1
            self.Sel.append(cpu(s, dev))
        # depth CFG folded in front of the head: one selector row 1.5 * cond - 0.5 * uncond (the head is linear)
        self.SelG = []
        for i in range(8):
            s = torch.zeros(1, 1, 1, 32); s[0, 0, 0, i] = CFG; s[0, 0, 0, 16 + i] = 1.0 - CFG
            self.SelG.append(cpu(s, dev, FP32))
        dm = torch.full((32, 32), -1e9)
        for b in (0, 16):
            for r in range(16):
                dm[b + r, b:b + r + 1] = 0.0
        self.dmask = cpu(dm[None, None], dev)
        self.B2 = cpu(torch.ones(1, 1, 2, 1), dev)
        lmmask = torch.zeros(1, 1, 1, C0W); lmmask[..., 16385:] = -1e9
        self.lmmask = cpu(lmmask, dev, FP32)
        self.neg174 = cpu(torch.full((1, 1, 1, 1024 - 50 * (C0W // 1024)), -1e9), dev, FP32)
        self.cw = [float(v) for v in cond_w]                    # softmax(cond_layer_logits), fp32
        self.mixw = cpu(torch.tensor(self.cw[1:8]).reshape(1, 1, 7, 1), dev, FP32)
        # persistent state
        self.H = ttnn.zeros([1, 1, 2, 4096], dtype=BF16, layout=TILE, device=dev, memory_config=DRAM)
        self.x_in = ttnn.zeros([1, 1, 2, 4096], dtype=BF16, layout=TILE, device=dev, memory_config=DRAM)
        self.pos_t = ttnn.from_torch(torch.zeros(2, dtype=torch.int32), dtype=ttnn.int32, device=dev)
        self.rot_idx = ttnn.from_torch(torch.zeros(1, 32, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=dev)
        self.fidx = ttnn.from_torch(torch.zeros(1, 1, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=dev)
        self.alive = cpu(torch.ones(1, 1, 1, 1), dev, FP32)
        self.nfr = cpu(torch.zeros(1, 1, 1, 1), dev, FP32)
        self.mcache = ttnn.zeros([2, 32, max_seq, 128], dtype=BF16, layout=TILE, device=dev, memory_config=DRAM)
        grid = dev.compute_with_storage_grid_size()
        bg = ttnn.num_cores_to_corerangeset(2, grid, row_wise=True)
        self.m_mem = ttnn.create_sharded_memory_config(shape=(32, 128), core_grid=bg, strategy=ttnn.ShardStrategy.HEIGHT,
                                                       orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                       use_height_and_width_as_shard_shape=True)
        # noise tables, preallocated at the maximum length (filled per song; nothing is allocated after a capture)
        z = lambda *sh: ttnn.zeros(list(sh), dtype=BF16, layout=RM, device=dev, memory_config=DRAM)  # noqa: E731
        if NOISE_CARD:
            import mm3_noise
            self.ring = mm3_noise.NoiseRing(dev, [C0W] + [1024] * 7, RING)
            self.G = {"hi0": self.ring.hi[0], "lo0": self.ring.lo[0], "hid": self.ring.hi[1:], "lod": self.ring.lo[1:]}
            self.nidx = ttnn.from_torch(torch.zeros(1, 1, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=dev)
        else:
            self.ring = None
            self.G = {"hi0": z(nframes_max, C0W), "lo0": z(nframes_max, C0W),
                      "hid": [z(nframes_max, 1024) for _ in range(7)], "lod": [z(nframes_max, 1024) for _ in range(7)]}
            self.nidx = None
        self.trace_frame = self.trace_pre = None

    # ------------------------------------------------------------------ inputs
    def _upload_noise(self, hi0, lo0, hid, lod):
        n = hi0.shape[0]
        pad = lambda t: t if n == self.NF else torch.cat([t, torch.zeros(self.NF - n, t.shape[1], dtype=t.dtype)])  # noqa: E731
        up = lambda t, dst: ttnn.copy_host_to_device_tensor(ttnn.from_torch(pad(t), dtype=BF16, layout=RM), dst)  # noqa: E731
        up(hi0, self.G["hi0"]); up(lo0, self.G["lo0"])
        for i in range(7):
            up(hid[i], self.G["hid"][i]); up(lod[i], self.G["lod"][i])

    def set_noise(self, sseed, nframes, first=None):
        """Gumbel tables for frames 0..nframes-1. With first: only the first `first` frames now; the rest is built in
        a background thread and uploaded by noise_poll() while the frames run (the model often ends the song early)."""
        import threading
        t0 = time.time()
        nframes = min(nframes, self.NF)
        n1 = nframes if first is None else min(first, nframes)
        self._noise_limit = n1
        self._upload_noise(*gumbel_tables(sseed, n1))
        self._noise_full = None
        if n1 < nframes:
            def bg():
                self._noise_full = gumbel_tables(sseed, nframes)
            self._noise_thread = threading.Thread(target=bg, daemon=True)
            self._noise_thread.start()
            self._noise_target = nframes
        else:
            self._noise_thread = None
        self.log(f"  noise tables {n1} of {nframes} frames {time.time() - t0:.1f}s")

    def noise_poll(self, frames_queued, margin=200):
        """Upload the full tables once the background build is done, at the latest when the queued frames come within
        `margin` of the uploaded rows (then wait for the thread)."""
        if getattr(self, "_noise_thread", None) is None:
            return
        if self._noise_full is None and frames_queued + margin < self._noise_limit:
            return
        self._noise_thread.join()
        self._upload_noise(*self._noise_full)
        self._noise_limit = self._noise_target
        self._noise_thread, self._noise_full = None, None

    def set_counters(self, pos, fidx):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((2,), pos, dtype=torch.int32), dtype=ttnn.int32), self.pos_t)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 32), pos, dtype=torch.int32), dtype=ttnn.uint32, layout=RM), self.rot_idx)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1), fidx, dtype=torch.int32), dtype=ttnn.uint32, layout=RM), self.fidx)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.ones(1, 1, 1, 1), dtype=FP32, layout=TILE), self.alive)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.zeros(1, 1, 1, 1), dtype=FP32, layout=TILE), self.nfr)

    # ------------------------------------------------------------------ pieces
    def _backbone(self):
        rot = self.rope.get_rot_mats(self.rot_idx)
        x = ttnn.clone(self.x_in, memory_config=DRAM)
        for lay in self.layers:
            x = lay(x, self.pos_t, rot, self.trans)
        h = T.rms4096(self.dev, x, self.S["n_out"], self.ck4, out_sharded=False)
        ttnn.deallocate(x)
        ttnn.copy(h, self.H)
        ttnn.deallocate(h)
        for t in rot:
            ttnn.deallocate(t)

    def _counters(self, frame=True):
        ts = (self.pos_t, self.rot_idx, self.fidx) if frame else (self.pos_t, self.rot_idx)
        if frame and self.ring is not None:
            ts = ts + (self.nidx,)
        for t in ts:
            n = ttnn.add(t, 1)
            ttnn.copy(n, t)
            ttnn.deallocate(n)

    def _noise(self, hi, lo):
        ix = self.nidx if self.ring is not None else self.fidx
        a = ttnn.embedding(ix, hi, layout=TILE)
        b = ttnn.embedding(ix, lo, layout=TILE)
        af = ttnn.typecast(a, FP32); bf = ttnn.typecast(b, FP32)
        ttnn.deallocate(a); ttnn.deallocate(b)
        n = ttnn.add(af, bf)
        ttnn.deallocate(af); ttnn.deallocate(bf)
        return ttnn.reshape(n, (1, 1, 1, n.shape[-1]))

    def _thr50(self, ref):
        """The 50th largest value of a [1,1,1,W] row (exact): one top-k for W = 1024, two stages for W = 17 x 1024."""
        W = ref.shape[-1]
        if W <= 1024:
            v, ix = ttnn.topk(ref, 50, dim=-1)
        elif THR64:
            # exact, without the slow non-tile-aligned concat: the top-64 of each of the 16 full rows (16 x 64 = 1024
            # candidates, a superset of the top-50), then the one value of row 17 (index 16384) as s:
            # 50th largest of the union = max(u50, min(s, u49))
            head = ttnn.slice(ref, [0, 0, 0, 0], [1, 1, 1, 16384])
            a, ia = ttnn.topk(ttnn.reshape(head, (1, 1, 16, 1024)), 64, dim=-1)
            ttnn.deallocate(ia); ttnn.deallocate(head)
            b = ttnn.reshape(a, (1, 1, 1, 1024))
            ttnn.deallocate(a)
            v, ix = ttnn.topk(b, 50, dim=-1)
            ttnn.deallocate(b); ttnn.deallocate(ix)
            u49 = ttnn.slice(v, [0, 0, 0, 48], [1, 1, 1, 49])
            u50 = ttnn.slice(v, [0, 0, 0, 49], [1, 1, 1, 50])
            ttnn.deallocate(v)
            sv = ttnn.slice(ref, [0, 0, 0, 16384], [1, 1, 1, 16385])
            mn = ttnn.minimum(sv, u49)
            thr = ttnn.maximum(u50, mn)
            ttnn.deallocate(sv); ttnn.deallocate(mn); ttnn.deallocate(u49); ttnn.deallocate(u50)
            return thr
        else:
            a, ia = ttnn.topk(ttnn.reshape(ref, (1, 1, W // 1024, 1024)), 50, dim=-1)
            ttnn.deallocate(ia)
            b = ttnn.reshape(a, (1, 1, 1, 50 * (W // 1024)))
            c = ttnn.concat([b, self.neg174], dim=-1)
            ttnn.deallocate(a)
            v, ix = ttnn.topk(c, 50, dim=-1)
            ttnn.deallocate(c)
        ttnn.deallocate(ix)
        thr = ttnn.slice(v, [0, 0, 0, 49], [1, 1, 1, 50])
        ttnn.deallocate(v)
        return thr

    def _draw_guided(self, guided, noise):
        """the depth draw on precombined guided logits: top-50 mask by the guided values, + Gumbel, argmax."""
        thr = self._thr50(guided)
        keep = ttnn.ge(guided, thr)
        ttnn.deallocate(thr)
        masked = ttnn.where(keep, guided, -1e9)
        ttnn.deallocate(keep)
        sc = ttnn.add(masked, noise)
        ttnn.deallocate(masked)
        scr = ttnn.to_layout(sc, RM)
        ttnn.deallocate(sc)
        idx = ttnn.argmax(scr, dim=-1, keepdim=True)
        ttnn.deallocate(scr)
        return ttnn.reshape(idx, (1, 1))

    def _draw(self, cond, unc, noise, mask_by_cond):
        """CFG 1.5, top-50 mask (by cond's top-50 for c0, by the guided values for depth), + Gumbel, argmax."""
        g1 = ttnn.multiply(cond, CFG)
        g2 = ttnn.multiply(unc, 1.0 - CFG)
        guided = ttnn.add(g1, g2)
        ttnn.deallocate(g1); ttnn.deallocate(g2)
        ref = cond if mask_by_cond else guided
        thr = self._thr50(ref)
        keep = ttnn.ge(ref, thr)
        ttnn.deallocate(thr)
        masked = ttnn.where(keep, guided, -1e9)
        ttnn.deallocate(keep); ttnn.deallocate(guided)
        sc = ttnn.add(masked, noise)
        ttnn.deallocate(masked)
        scr = ttnn.to_layout(sc, RM)
        ttnn.deallocate(sc)
        idx = ttnn.argmax(scr, dim=-1, keepdim=True)
        ttnn.deallocate(scr)
        return ttnn.reshape(idx, (1, 1))

    def _emb(self, idx, tbl):
        e = ttnn.embedding(idx, tbl, layout=TILE)
        return ttnn.reshape(e, (1, 1, 1, 4096))

    def _forced_idx(self, k):
        """eager debug only: the reference code (c0 index + 1 for k = 0) as the draw result."""
        v = int(self.forced[k]) + (1 if k == 0 else 0)
        return ttnn.from_torch(torch.tensor([[v]], dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=self.dev)

    def _frame_codes(self, dbg=None):
        S, H = self.S, self.H
        lg = T.gather_cols(ttnn.linear(H, S["lm"], dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ck4))
        cond = ttnn.slice(lg, [0, 0, 0, 0], [1, 1, 1, C0W])
        unc = ttnn.slice(lg, [0, 0, 1, 0], [1, 1, 2, C0W])
        ttnn.deallocate(lg)
        cond2 = ttnn.add(cond, self.lmmask)
        ttnn.deallocate(cond)
        merged = self.ring is not None and self.ring.merged
        if merged:
            nall = self._noise(self.ring.hiall, self.ring.loall)                # [1,1,1,24576] fp32, one lookup
            n0 = ttnn.slice(nall, [0, 0, 0, 0], [1, 1, 1, C0W])
        else:
            n0 = self._noise(self.G["hi0"], self.G["lo0"])
        idx0 = self._draw(cond2, unc, n0, True)
        if getattr(self, "forced", None) is not None:
            idx0 = self._forced_idx(0)
        ttnn.deallocate(cond2); ttnn.deallocate(unc); ttnn.deallocate(n0)
        if dbg is not None and isinstance(dbg, list):
            dbg.append(T.host(idx0).flatten()[0].item())
        c0raw = self._emb(idx0, S["c0raw"])
        c0proj = self._emb(idx0, S["c0proj"])
        projH = T.gather_cols(ttnn.linear(H, S["wproj"], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck4))
        s1 = ttnn.matmul(self.A0, projH, dtype=BF16, memory_config=DRAM)
        s2 = ttnn.matmul(self.Q[1], c0proj, dtype=BF16, memory_config=DRAM)
        seq = ttnn.add(s1, s2)
        ttnn.deallocate(s1); ttnn.deallocate(s2); ttnn.deallocate(projH); ttnn.deallocate(c0proj)
        fb = ttnn.typecast(c0raw, FP32)
        ttnn.deallocate(c0raw)
        hc = ttnn.typecast(ttnn.slice(H, [0, 0, 0, 0], [1, 1, 1, 4096]), FP32)
        m = ttnn.multiply(hc, self.cw[0])
        ttnn.deallocate(hc)
        for i in range(1, 8):
            x = ttnn.add(seq, S["pos64"], memory_config=DRAM)
            for lay in S["dp"]:
                x = lay(x, self.dmask)
            h = T.rms4096(self.dev, x, S["dp_n"], self.ck4, out_sharded=False)
            ttnn.deallocate(x)
            fold = DEPTH_CFG_FOLD and MIX_LAST
            if fold:            # guided row straight from h (fp32), one head row, no cond / uncond slices
                Z = ttnn.matmul(self.SelG[i], h, dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ck4)
            else:
                Z = ttnn.matmul(self.Sel[i], h, dtype=BF16, memory_config=DRAM)      # rows cond / uncond of pos i
            if dbg is not None and isinstance(dbg, dict):
                Zd = ttnn.matmul(self.Sel[i], h, dtype=BF16, memory_config=DRAM)
                dbg.setdefault("z", []).append(T.host(Zd).float().reshape(-1, 4096)[:2])
                ttnn.deallocate(Zd)
            if MIX_LAST and i == 7:
                # causal depth decoder: the last pass's rows 1..7 equal each pass's own output row (same inputs at
                # positions <= i), so the frame mix is one weighted row sum here instead of 7 updates
                rows = ttnn.typecast(ttnn.slice(h, [0, 0, 1, 0], [1, 1, 8, 4096]), FP32)
                wsum = ttnn.sum(ttnn.multiply(rows, self.mixw), dim=-2, keepdim=True)
                ttnn.deallocate(rows)
                m2 = ttnn.add(m, wsum)
                ttnn.deallocate(m); ttnn.deallocate(wsum)
                m = m2
            ttnn.deallocate(h)
            if not MIX_LAST:
                zc = ttnn.typecast(ttnn.slice(Z, [0, 0, 0, 0], [1, 1, 1, 4096]), FP32)
                m2 = ttnn.add(m, ttnn.multiply(zc, self.cw[i]))
                ttnn.deallocate(m); ttnn.deallocate(zc)
                m = m2
            lg = T.gather_cols(ttnn.linear(Z, S["heads"][i - 1], dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ck4))
            ttnn.deallocate(Z)
            if fold:
                c, u = lg, None
            else:
                c = ttnn.slice(lg, [0, 0, 0, 0], [1, 1, 1, 1024])
                u = ttnn.slice(lg, [0, 0, 1, 0], [1, 1, 2, 1024])
                ttnn.deallocate(lg)
            if merged:
                o_ = self.ring.offs[i]
                nz = ttnn.slice(nall, [0, 0, 0, o_], [1, 1, 1, o_ + 1024])
            else:
                nz = self._noise(self.G["hid"][i - 1], self.G["lod"][i - 1])
            if fold and DEPTH_DRAW_KERNEL:      # mask + noise + argmax in one program (bit-exact vs _draw_guided)
                idx = mm3_kern.depth_draw(self.dev, c, nz)
            else:
                idx = self._draw_guided(c, nz) if fold else self._draw(c, u, nz, False)
            if getattr(self, "forced", None) is not None:
                idx = self._forced_idx(i)
            ttnn.deallocate(c); ttnn.deallocate(nz)
            if u is not None:
                ttnn.deallocate(u)
            if dbg is not None and isinstance(dbg, list):
                dbg.append(T.host(idx).flatten()[0].item())
            er = self._emb(idx, S["xraw"][i - 1])
            fb2 = ttnn.add(fb, ttnn.typecast(er, FP32))
            ttnn.deallocate(fb); ttnn.deallocate(er)
            fb = fb2
            if i < 7:
                ep = self._emb(idx, S["xproj"][i - 1])
                sq = ttnn.matmul(self.Q[i + 1], ep, dtype=BF16, memory_config=DRAM)
                seq2 = ttnn.add(seq, sq)
                ttnn.deallocate(seq); ttnn.deallocate(sq); ttnn.deallocate(ep)
                seq = seq2
            ttnn.deallocate(idx)
        ttnn.deallocate(seq)
        if merged:
            ttnn.deallocate(nall)
        # feedback (both rows) -> x_in
        fbs = ttnn.multiply(fb, 8 ** -0.5)
        ttnn.deallocate(fb)
        fbb = ttnn.typecast(fbs, BF16)
        ttnn.deallocate(fbs)
        x2 = ttnn.matmul(self.B2, fbb, dtype=BF16, memory_config=DRAM)
        ttnn.deallocate(fbb)
        ttnn.copy(x2, self.x_in)
        ttnn.deallocate(x2)
        # frame mix -> frame buffer row pos_t (both batch rows carry it)
        mb = ttnn.typecast(m, BF16)
        ttnn.deallocate(m)
        m2 = ttnn.matmul(self.B2, mb, dtype=BF16, memory_config=DRAM)
        ttnn.deallocate(mb)
        m3 = ttnn.reshape(m2, (1, 2, 32, 128))
        m4 = ttnn.to_memory_config(m3, self.m_mem)
        ttnn.experimental.paged_update_cache(self.mcache, m4, update_idxs_tensor=self.pos_t)
        ttnn.deallocate(m4)
        if m3.buffer_address() != m2.buffer_address():
            ttnn.deallocate(m3)
        ttnn.deallocate(m2)
        # alive / frame count: alive *= (idx0 != stop); nfr += alive
        f0 = ttnn.typecast(ttnn.reshape(idx0, (1, 1, 1, 1)), FP32)
        f0t = ttnn.to_layout(f0, TILE)
        ok = ttnn.gt(f0t, 0.5)
        ttnn.deallocate(f0); ttnn.deallocate(f0t); ttnn.deallocate(idx0)
        ttnn.multiply(self.alive, ok, output_tensor=self.alive)
        ttnn.deallocate(ok)
        ttnn.add(self.nfr, self.alive, output_tensor=self.nfr)

    def frame(self, dbg=None):
        self._frame_codes(dbg)
        self._backbone()
        self._counters()

    def pre_step(self):
        self._backbone()
        self._counters(frame=False)

    # ------------------------------------------------------------------ driver
    def set_nidx(self, v):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1), v, dtype=torch.int32), dtype=ttnn.uint32, layout=RM), self.nidx)

    def capture(self):
        ttnn.synchronize_device(self.dev)
        if self.ring is not None:
            self.ring.compute()
            ttnn.synchronize_device(self.dev)
            self.ring.capture()
        self.trace_pre = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.pre_step()
        ttnn.end_trace_capture(self.dev, self.trace_pre, cq_id=0)
        self.trace_frame = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.frame()
        ttnn.end_trace_capture(self.dev, self.trace_frame, cq_id=0)
        ttnn.synchronize_device(self.dev)

    PF_BUCKETS = (128, 256, 512, 768) if os.environ.get("MM3_PF768", "0") == "1" else (128, 256, 512)   # 768: long lyric prompts

    def prefill_chunked(self, ids, uids):
        """The prompt (both CFG rows) through the backbone in 32-row chunks (eager; bucketed static shapes, all
        compiled in the warm-up): K/V of positions 0..P-1 in the cache, H = the last token's normed hidden."""
        P = len(ids)
        Pp = next(b for b in self.PF_BUCKETS if b >= P)
        if not hasattr(self, "_pf_rope"):
            self._pf_rope = {}
            trans = self.rope.get_both_trans_mats()["prefill"]
            for bk in self.PF_BUCKETS:
                cos = ttnn.slice(self.rope.cos_matrix_prefill, [0, 0, 0, 0], [1, 1, bk, 128])
                sin = ttnn.slice(self.rope.sin_matrix_prefill, [0, 0, 0, 0], [1, 1, bk, 128])
                self._pf_rope[bk] = (cos, sin, trans)
            self._pf_sel = {bk: ttnn.zeros([1, 1, 32, bk], dtype=BF16, layout=TILE, device=self.dev, memory_config=DRAM)
                            for bk in self.PF_BUCKETS}
        cos, sin, trans = self._pf_rope[Pp]
        lasts = []
        for b, row in enumerate((ids, uids)):
            e = torch.zeros(1, 1, Pp, 4096)
            e[0, 0, :P] = self.embed[torch.tensor(row)].float()
            x = ttnn.from_torch(e.to(torch.bfloat16), dtype=BF16, layout=TILE, device=self.dev, memory_config=DRAM)
            for lay in self.layers:
                x = T.layer_prefill_row(lay, x, b, cos, sin, trans)
            sel = self._pf_sel[Pp]
            oh = torch.zeros(1, 1, 32, Pp); oh[0, 0, 0, P - 1] = 1.0
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(oh.to(torch.bfloat16), dtype=BF16, layout=TILE), sel)
            r32 = ttnn.matmul(sel, x, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck4)
            lasts.append(ttnn.slice(r32, [0, 0, 0, 0], [1, 1, 1, 4096]))
            ttnn.deallocate(r32)
            ttnn.deallocate(x)
        hl = ttnn.concat(lasts, dim=2)                                       # [1,1,2,4096]
        h = ttnn.rms_norm(hl, epsilon=1e-6, weight=self.S["n_out"], compute_kernel_config=self.ck4)
        ttnn.copy(h, self.H)
        ttnn.deallocate(h); ttnn.deallocate(hl)
        for t_ in lasts:
            ttnn.deallocate(t_)
        self.set_counters(P, 0)

    def warm_prefill(self):
        for bk in self.PF_BUCKETS:
            self.prefill_chunked([0] * (bk - 3), [0] * (bk - 3))
        ttnn.synchronize_device(self.dev)

    def read_counters(self):
        a = T.host(self.alive).flatten()[0].item()
        n = T.host(self.nfr).flatten()[0].item()
        return a, int(round(n))

    def generate(self, ids, uids, sseed, max_frames, check_every=25, warm=True, verbose=False, on_progress=None):
        """Prefill (traced decode steps) + frames. Returns (frames emitted F, timing dict). The frame mix of frame f
        (f >= 1) is in mcache row P + f."""
        P = len(ids)
        tm = {}
        if self.ring is None:
            self.set_noise(sseed, max_frames + check_every + 2, first=int(os.environ.get("MM3_NOISE_FIRST", "100000")))
        else:
            self.ring.set_seed(sseed)
        assert (self.ring is not None or max_frames + check_every + 2 <= self.NF) and P + max_frames + check_every + 2 <= self.max_seq
        emb = self.embed
        rows = torch.tensor([ids, uids])
        xs = [ttnn.from_torch(emb[rows[:, p]][None, None].to(torch.bfloat16), dtype=BF16, layout=TILE) for p in range(P)]
        self.set_counters(0, 0)
        t0 = time.time()
        if self.trace_frame is None:
            # warm-up (compile) on prompt token 0 and a throwaway frame, then reset and capture
            ttnn.copy_host_to_device_tensor(xs[0], self.x_in)
            self.pre_step()
            self.frame()
            ttnn.synchronize_device(self.dev)
            tm["compile_s"] = time.time() - t0
            self.capture()
            tm["capture_s"] = time.time() - t0 - tm["compile_s"]
            self.set_counters(0, 0)
        tp = time.time()
        if os.environ.get("MM3_PREFILL", "chunk") == "chunk" and P <= self.PF_BUCKETS[-1]:
            self.prefill_chunked(ids, uids)
        else:
            for p in range(P):
                ttnn.copy_host_to_device_tensor(xs[p], self.x_in)
                ttnn.execute_trace(self.dev, self.trace_pre, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.dev)
        tm["prefill_s"] = time.time() - tp
        # frames: frame f's backbone runs at position P + f
        ta = time.time()
        n_exec = 0
        F = None
        last_ref = None
        while True:
            if self.ring is not None and (last_ref is None or n_exec - last_ref >= RING // 2):
                self.ring.refresh(n_exec)            # rows 0..255 = frames n_exec..n_exec+255
                self.set_nidx(0)
                last_ref = n_exec
            ttnn.execute_trace(self.dev, self.trace_frame, cq_id=0, blocking=False)
            n_exec += 1
            if n_exec % check_every == 0 or n_exec >= max_frames + 1:
                self.noise_poll(n_exec + check_every)
                alive, nf = self.read_counters()
                if on_progress is not None:
                    on_progress(P, nf - 1)
                if verbose and n_exec % 250 == 0:
                    self.log(f"   frames run {n_exec} alive {alive} nfr {nf}")
                if alive < 0.5 or nf >= max_frames + 1:
                    F = min(nf, max_frames + 1) - 1          # frame 0 (from the prefill) is not emitted
                    break
        ttnn.synchronize_device(self.dev)
        tm["ar_s"] = time.time() - ta
        tm["frames_run"] = n_exec
        tm["frames"] = F
        tm["ms_per_frame"] = tm["ar_s"] / n_exec * 1000
        tm["stop"] = alive < 0.5
        return F, P, tm

    def window_block(self, P, s0, T_, TP=224):
        """[1,1,TP,4096] device: the frame mixes of frames s0..s0+T_-1 (rows >= T_ zero), by a one-hot gather matmul
        over the whole frame buffer. Fixed shapes for every window: a slice at a per-window offset would compile a new
        program (and keep a small DRAM buffer) after the trace capture."""
        if not hasattr(self, "_gsel"):
            self._gsel = ttnn.zeros([1, 1, TP, self.max_seq], dtype=BF16, layout=TILE, device=self.dev, memory_config=DRAM)
        g = torch.zeros(1, 1, TP, self.max_seq)
        g[0, 0, torch.arange(T_), P + 1 + s0 + torch.arange(T_)] = 1.0
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(g.to(torch.bfloat16), dtype=BF16, layout=TILE), self._gsel)
        mc0 = ttnn.slice(self.mcache, [0, 0, 0, 0], [1, 32, self.max_seq, 128])
        mp = ttnn.permute(mc0, (0, 2, 1, 3))
        ttnn.deallocate(mc0)
        mf = ttnn.reshape(mp, (1, 1, self.max_seq, 4096))
        out = ttnn.matmul(self._gsel, mf, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck4)
        ttnn.deallocate(mp)
        return out

    def window_mix(self, P, s0, T_):
        """[T_, 4096] bf16 host copy of the frame mixes of frames s0..s0+T_-1 (fixed-shape gather)."""
        b = self.window_block(P, s0, T_)
        h = T.host(b)[0, 0, :T_].contiguous()
        ttnn.deallocate(b)
        return h

    def window_mix_old(self, P, s0, T_):
        """[T_, 4096] bf16 host copy of the frame mixes of frames s0..s0+T_-1 (frame k at row P + 1 + k)."""
        r0 = P + 1 + s0
        sl = ttnn.slice(self.mcache, [0, 0, r0, 0], [1, 32, r0 + T_, 128])
        h = T.host(sl)
        ttnn.deallocate(sl)
        return h[0].permute(1, 0, 2).reshape(T_, 4096).contiguous()

    def frames_mix(self, P, F):
        """[F, 4096] fp32 host copy of the frame mixes (debug / host condition)."""
        mc = T.host(self.mcache)[0]                        # [32, S, 128]
        rows = mc[:, P + 1:P + 1 + F]                             # frames 1..F
        return rows.permute(1, 0, 2).reshape(F, 4096).float()
