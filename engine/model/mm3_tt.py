# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Music3 on one Tenstorrent p150a (Exit the Moat Ep6, worker mm3): ttnn building blocks.

Backbone: Qwen3 decode for the 2 CFG rows (cond, uncond) as batch B=2. q/k weights (and q/k norm weights) are
permuted from HF rotate-half order to Meta interleaved order so tt_transformers' rotary_embedding_llama applies.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import os

import torch
import ttnn

from models.tt_transformers.tt.rope import RotarySetup

ROOT = Path(os.environ.get("MM3_WEIGHTS_DIR", "/models/minimax-music3"))
BF16 = ttnn.bfloat16
FP32 = ttnn.float32
TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


CACHE = Path(os.environ.get("MM3_CACHE", os.environ.get("MM3_CACHE_DIR", "/data/cache/minimax-music3")))
BFP8 = ttnn.bfloat8_b
WDT = {"bf16": BF16, "bfp8": BFP8}[os.environ.get("MM3_WDT", "bfp8")]   # matmul weights (the preset: bfp8)
_DT_NAME = {BF16: "bf16", BFP8: "bfp8", FP32: "fp32"}
CACHE_LOG = []                  # (file, built?) for the converter's sha256 list


def wget(dev, name, fn, dtype=BF16, layout=TILE, mem=DRAM):
    """Weight from the on-disk ttnn cache (<CACHE>/<dtype>/<name>.tensorbin); fn() builds the torch tensor on a miss."""
    path = CACHE / _DT_NAME[dtype] / f"{name}.tensorbin"
    if path.exists():
        CACHE_LOG.append((str(path), False))
        return ttnn.load_tensor(str(path), device=dev)
    t = fn()
    h = ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout)
    if not CACHE.is_dir() or os.stat(CACHE).st_dev == os.stat("/").st_dev:
        raise RuntimeError(f"weight cache {CACHE} is not a mounted host directory (would write into the container "
                           "overlay on the SATA root): mount it in run.sh")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.tensorbin")
    ttnn.dump_tensor(str(tmp), h)
    os.replace(tmp, path)
    CACHE_LOG.append((str(path), True))
    return ttnn.to_device(h, dev, memory_config=mem) if dev is not None else None


TP = int(os.environ.get("MM3_TP", "1"))     # tensor parallel over a 1 x TP mesh (TP=2: devices 0 + 3)
# Head padding for any TP (mm4): kv groups / depth heads rounded up to a multiple of TP with zero heads (zero q, k, v
# columns and zero o rows: the padded heads attend to zeros and add nothing). TP=2 / 4: no padding.
BB_KV = -(-8 // TP) * TP                     # backbone kv heads incl. padding (TP=3: 9)
BB_Q = 4 * BB_KV                             # backbone q heads incl. padding (GQA 4:1; TP=3: 36)
DP_H = -(-16 // TP) * TP                     # depth heads incl. padding (TP=3: 18)
HEAD_SPLIT = TP > 1 and 544 % TP == 0 and 32 % TP == 0   # BF16 heads column-split (TP=2/4); else replicated (TP=3)


def pad_cols(t, n):
    return t if t.shape[1] == n else torch.cat([t, t.new_zeros(t.shape[0], n - t.shape[1])], 1)


def pad_rows(t, n):
    return t if t.shape[0] == n else torch.cat([t, t.new_zeros(n - t.shape[0], t.shape[1])], 0)


def host(t):
    """A device tensor to torch (device 0's copy on a mesh: replicated tensors are equal on every card)."""
    if TP > 1:
        t = ttnn.get_device_tensors(t)[0]
    return ttnn.to_torch(t)


def allreduce(t):
    """Sum of the per-card partials, replicated on every card: all_gather on dim 1 + fast_reduce_nc (14.8 us for a
    [1,1,32,4096] bf16 row on 0 + 3, vs 18.6 us all_reduce links2; t_ccl.py). Interleaved DRAM in and out."""
    if TP == 1:
        return t
    g = ttnn.all_gather(t, 1, topology=ttnn.Topology.Linear)
    r = ttnn.experimental.fast_reduce_nc(g, dims=[1], output=None, compute_kernel_config=None)
    ttnn.deallocate(g)
    return r


def gather_cols(t):
    """Column-split outputs (per card [.., N / TP]) -> the full row on every card (all_gather on dim 3: a copy)."""
    if TP == 1 or not HEAD_SPLIT:
        return t
    g = ttnn.all_gather(t, 3, topology=ttnn.Topology.Linear)
    ttnn.deallocate(t)
    return g


def wget_split(dev, name, fn, dtype, dim, arrange):
    """A TP-sharded weight: card c gets slice c of arrange(full) along dim. The full tensor comes from the 1-card cache
    (<CACHE>/<dtype>/<name>.tensorbin) when present, else fn(); all splits are on whole tiles, so BFP8 values come out
    exactly as in the 1-card cache. Cached per TP in <CACHE>/tp<TP>/<dtype>/<name>.tensorbin (multi-device file)."""
    path = CACHE / f"tp{TP}" / _DT_NAME[dtype] / f"{name}.tensorbin"
    if path.exists():
        CACHE_LOG.append((str(path), False))
        return ttnn.load_tensor(str(path), device=dev)
    src = CACHE / _DT_NAME[dtype] / f"{name}.tensorbin"
    full = ttnn.to_torch(ttnn.load_tensor(str(src))) if src.exists() else fn()
    t = arrange(full.float() if full.dtype != torch.float32 else full)
    h = ttnn.from_torch(t.contiguous(), dtype=dtype, layout=TILE, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=dim))
    if not CACHE.is_dir() or os.stat(CACHE).st_dev == os.stat("/").st_dev:
        raise RuntimeError(f"weight cache {CACHE} is not a mounted host directory: mount it in run.sh")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.tensorbin")
    ttnn.dump_tensor(str(tmp), h)
    os.replace(tmp, path)
    CACHE_LOG.append((str(path), True))
    return ttnn.to_device(h, dev, memory_config=DRAM)


def cols_heads(parts):
    """arrange() for a fused [K, sum(parts)] projection: card c gets columns c/TP of every part (heads stay whole)."""
    def f(full):
        offs = [0]
        for p in parts:
            offs.append(offs[-1] + p)
        cards = []
        for c in range(TP):
            cards.append(torch.cat([full[:, offs[i] + c * p // TP: offs[i] + (c + 1) * p // TP] for i, p in enumerate(parts)], 1))
        return torch.cat(cards, 1)
    return f


def same(full):
    return full


class LazySafetensors:
    """key -> tensor from a sharded safetensors checkpoint, opened on first use."""

    def __init__(self, d: Path):
        self.d = d
        self.idx = json.load(open(d / "model.safetensors.index.json"))["weight_map"]
        self.h = {}

    def __call__(self, k):
        from safetensors import safe_open
        f = self.idx[k]
        if f not in self.h:
            self.h[f] = safe_open(str(self.d / f), "pt")
        return self.h[f].get_tensor(k)


def hf_to_meta_rows(w: torch.Tensor, n_heads: int, hd: int) -> torch.Tensor:
    """Rows of a q/k projection [n_heads*hd, in]: per head (r0..r63, i0..i63) -> (r0, i0, r1, i1, ...)."""
    w = w.view(n_heads, 2, hd // 2, -1).transpose(1, 2).reshape(n_heads * hd, -1)
    return w


def hf_to_meta_1d(v: torch.Tensor) -> torch.Tensor:
    hd = v.shape[-1]
    return torch.stack((v[: hd // 2], v[hd // 2:]), -1).flatten()


def to_dev(t, dev, dtype=BF16, layout=TILE, mem=DRAM):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=mem)


def norm_w(w: torch.Tensor, dev):
    d = w.shape[-1]
    return ttnn.from_torch(w.float().reshape(1, 1, d // 32, 32).to(torch.bfloat16), dtype=BF16, layout=RM,
                           device=dev, memory_config=DRAM)


def ckc(dev, fid=ttnn.MathFidelity.HiFi4, fp32=True):
    return ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, fp32_dest_acc_en=fp32,
                                                  packer_l1_acc=True, math_approx_mode=False)


DBG = os.environ.get("MM3_DBG", "0") == "1"


def _d(dev, name, t=None):
    if DBG:
        ttnn.synchronize_device(dev)
        print("  op", name, None if t is None else (tuple(t.shape), t.memory_config().memory_layout), flush=True)


_RMS = {}
QK_FUSED = os.environ.get("MM3_QK_FUSED", "1" if TP > 1 else "0") == "1"   # tt-kernels-style attnp for 16 / 4 heads
PROBE_SKIP_QK = os.environ.get("MM3_PROBE_SKIP_QK", "0") == "1"
FUSED_KV_UPDATE = os.environ.get("MM3_FUSED_KV", "1") == "1"
SHARDED_RMS = os.environ.get("MM3_SRMS", "1") == "1"


def _rms_mem():
    if "mem" not in _RMS:
        _RMS["mem"] = ttnn.create_sharded_memory_config((32, 128), ttnn.CoreGrid(y=4, x=8), ttnn.ShardStrategy.WIDTH,
                                                        ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
        _RMS["pc"] = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(8, 4),
                                                                 subblock_w=4, block_h=1, block_w=4, inplace=False)
    return _RMS["mem"]


def rms4096(dev, x, w, ck, out_sharded=True):
    """RMSNorm over 4096 on 32 cores (width-sharded 32 x 128): 7 us instead of 66 us interleaved. The sharded output
    is exactly the input layout of the DRAM-sharded linears (k = 4096, 32 cores, grid 8 x 4)."""
    if not SHARDED_RMS:
        return ttnn.rms_norm(x, epsilon=1e-6, weight=w, compute_kernel_config=ck)
    _rms_mem()
    if False:
        _RMS["mem"] = ttnn.create_sharded_memory_config((32, 128), ttnn.CoreGrid(y=4, x=8), ttnn.ShardStrategy.WIDTH,
                                                        ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
        _RMS["pc"] = ttnn.LayerNormShardedMultiCoreProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(8, 4),
                                                                 subblock_w=4, block_h=1, block_w=4, inplace=False)
    xs = ttnn.to_memory_config(x, _RMS["mem"])
    y = ttnn.rms_norm(xs, epsilon=1e-6, weight=w, program_config=_RMS["pc"], memory_config=_RMS["mem"],
                      compute_kernel_config=ck)
    if xs.buffer_address() != x.buffer_address():
        ttnn.deallocate(xs)
    if out_sharded:
        return y
    yi = ttnn.to_memory_config(y, DRAM)
    ttnn.deallocate(y)
    return yi


def _free(src, *outs):
    """Deallocate src unless an op returned it unchanged (to_memory_config is a no-op for equal configs)."""
    for o in outs:
        if o.buffer_address() == src.buffer_address():
            return
    ttnn.deallocate(src)


class TTBackboneLayer:
    def __init__(self, dev, w, i: int, max_seq: int, B: int = 2, wdt=None):
        """w: key -> torch tensor (dict or LazySafetensors); weights come from the cache when present."""
        self.dev, self.B = dev, B
        wdt = wdt or WDT
        p = f"model.layers.{i}."
        nh, nkv, hd = 32, 8, 128
        self.nh, self.nkv, self.hd = nh, nkv, hd
        W = lambda k: w(p + k) if callable(w) else w[p + k]  # noqa: E731
        n = f"bb.{i}."

        def qkv():
            q = hf_to_meta_rows(W("self_attn.q_proj.weight").float(), nh, hd)
            k = hf_to_meta_rows(W("self_attn.k_proj.weight").float(), nkv, hd)
            return torch.cat([q, k, W("self_attn.v_proj.weight").float()], 0).T.to(torch.bfloat16)
        if TP > 1 and dev is not None:     # column-parallel qkv / gate / up, row-parallel o / down
            ar_qkv = cols_heads([BB_Q * hd, BB_KV * hd, BB_KV * hd])
            self.wqkv = wget_split(dev, n + "qkv", qkv, wdt, 1, lambda f: ar_qkv(torch.cat([
                pad_cols(f[:, :nh * hd], BB_Q * hd), pad_cols(f[:, nh * hd:(nh + nkv) * hd], BB_KV * hd),
                pad_cols(f[:, (nh + nkv) * hd:], BB_KV * hd)], 1)))
            self.wo = wget_split(dev, n + "o", lambda: W("self_attn.o_proj.weight").T, wdt, 0, lambda f: pad_rows(f, BB_Q * hd))
            self.wg = wget_split(dev, n + "gate", lambda: W("mlp.gate_proj.weight").T, wdt, 1, same)
            self.wu = wget_split(dev, n + "up", lambda: W("mlp.up_proj.weight").T, wdt, 1, same)
            self.wd = wget_split(dev, n + "down", lambda: W("mlp.down_proj.weight").T, wdt, 0, same)
            nh, nkv = BB_Q // TP, BB_KV // TP
            self.nh, self.nkv = nh, nkv
        else:
            self.wqkv = wget(dev, n + "qkv", qkv, wdt)
            self.wo = wget(dev, n + "o", lambda: W("self_attn.o_proj.weight").T, wdt)
            self.wg = wget(dev, n + "gate", lambda: W("mlp.gate_proj.weight").T, wdt)
            self.wu = wget(dev, n + "up", lambda: W("mlp.up_proj.weight").T, wdt)
            self.wd = wget(dev, n + "down", lambda: W("mlp.down_proj.weight").T, wdt)
        nw = lambda v: v.float().reshape(1, 1, -1, 32).to(torch.bfloat16)  # noqa: E731
        self.n_in = wget(dev, n + "n_in", lambda: nw(W("input_layernorm.weight")), BF16, RM)
        self.n_post = wget(dev, n + "n_post", lambda: nw(W("post_attention_layernorm.weight")), BF16, RM)
        self.n_q = wget(dev, n + "n_q", lambda: nw(hf_to_meta_1d(W("self_attn.q_norm.weight").float())), BF16, RM)
        self.n_k = wget(dev, n + "n_k", lambda: nw(hf_to_meta_1d(W("self_attn.k_norm.weight").float())), BF16, RM)
        if dev is None:
            return
        import mm3_ds
        ckm = ckc(dev, getattr(ttnn.MathFidelity, os.environ.get('MM3_BB_FID', 'HiFi2')), True)
        self.lqkv = mm3_ds.DSLinear(dev, self.wqkv, 4096, (nh + 2 * nkv) * hd, 32, ckm, nc=8 if TP == 3 else None)
        self.lo = mm3_ds.DSLinear(dev, self.wo, nh * hd, 4096, 32, ckm, nc=8 if TP > 1 else None)   # 2048 x 4096: 35 -> 23 us on 8 cores
        self.lg = mm3_ds.DSLinear(dev, self.wg, 4096, 12288 // TP, 32, ckm)
        self.lu = mm3_ds.DSLinear(dev, self.wu, 4096, 12288 // TP, 32, ckm)
        self.ld = mm3_ds.DSLinear(dev, self.wd, 12288 // TP, 4096, 32, ckm)
        self.wqkv, self.wo, self.wg, self.wu, self.wd = self.lqkv.w, self.lo.w, self.lg.w, self.lu.w, self.ld.w
        kvdt = BFP8 if os.environ.get("MM3_KV_BFP8", "1") == "1" else BF16
        self.kc = ttnn.zeros([B, nkv, max_seq, hd], dtype=kvdt, layout=TILE, device=dev, memory_config=DRAM)
        self.vc = ttnn.zeros([B, nkv, max_seq, hd], dtype=kvdt, layout=TILE, device=dev, memory_config=DRAM)
        self.ck = ckc(dev, getattr(ttnn.MathFidelity, os.environ.get('MM3_BB_FID', 'HiFi2')), True)
        self.ck_attn = ckc(dev, ttnn.MathFidelity.HiFi4, True)
        self.ck_sdpa = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("MM3_DSDPA_FID", "HiFi4")),
            fp32_dest_acc_en=os.environ.get("MM3_DSDPA_FP32", "1") == "1", packer_l1_acc=True, math_approx_mode=False)
        grid = dev.compute_with_storage_grid_size()
        self.batch_grid = ttnn.num_cores_to_corerangeset(B, grid, row_wise=True)
        self.kv_mem = ttnn.create_sharded_memory_config(shape=(32, hd), core_grid=self.batch_grid,
                                                        strategy=ttnn.ShardStrategy.HEIGHT,
                                                        orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                        use_height_and_width_as_shard_shape=True)
        # v on its own cores (next to k's) so one paged_fused_update_cache writes both caches (17 -> 9 us)
        g2 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(B + i, 0), ttnn.CoreCoord(B + i, 0)) for i in range(B)])
        self.kv_mem2 = ttnn.create_sharded_memory_config(shape=(32, hd), core_grid=g2, strategy=ttnn.ShardStrategy.HEIGHT,
                                                         orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                         use_height_and_width_as_shard_shape=True)
        self.sdpa_cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(8, 8),
                                               q_chunk_size=32, k_chunk_size=128, exp_approx_mode=False)

    def __call__(self, x, pos_t, rot, trans):
        """x [1,1,B,4096] bf16 (DRAM or the 32-core width-sharded L1 layout); pos_t int32 [B] device; rot=(cos,sin)
        from RotarySetup. -> new x (L1 width-sharded when L1_RESID: the residual stream, norms, DS linears and the MLP
        stay in L1; only the attention block leaves it)."""
        if L1_RESID:
            return self._call_l1(x, pos_t, rot, trans)
        h = rms4096(self.dev, x, self.n_in, self.ck_attn)
        _d(self.dev, 'norm_in', h)
        qkv = self.lqkv(h)
        ttnn.deallocate(h)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(qkv, num_heads=self.nh, num_kv_heads=self.nkv,
                                                                memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
        _d(self.dev, 'heads', q)
        ttnn.deallocate(qkv)
        qi = ttnn.to_memory_config(q, DRAM)
        ki = ttnn.to_memory_config(k, DRAM)
        _free(q, qi); _free(k, ki)
        qn = ttnn.rms_norm(qi, epsilon=1e-6, weight=self.n_q, compute_kernel_config=self.ck_attn)
        kn = ttnn.rms_norm(ki, epsilon=1e-6, weight=self.n_k, compute_kernel_config=self.ck_attn)
        _d(self.dev, 'qknorm', qn)
        ttnn.deallocate(qi); ttnn.deallocate(ki)
        qs = ttnn.to_memory_config(qn, rot[0].memory_config())
        ks = ttnn.to_memory_config(kn, rot[0].memory_config())
        _d(self.dev, 'to_rot_mem', qs)
        _free(qn, qs); _free(kn, ks)
        qr = ttnn.experimental.rotary_embedding_llama(qs, rot[0], rot[1], trans, is_decode_mode=True)
        kr = ttnn.experimental.rotary_embedding_llama(ks, rot[0], rot[1], trans, is_decode_mode=True)
        _d(self.dev, 'rope', qr)
        ttnn.deallocate(qs); ttnn.deallocate(ks)
        kr2 = ttnn.to_memory_config(kr, self.kv_mem)
        v2 = ttnn.to_memory_config(v, self.kv_mem)
        _d(self.dev, 'kv_mem', kr2); _d(self.dev, 'v_mem', v2)
        _free(kr, kr2); _free(v, v2)
        if DBG: print('  kc', self.kc.shape, self.kc.layout, 'pos', pos_t.shape, pos_t.dtype, pos_t.layout, flush=True)
        ttnn.experimental.paged_update_cache(self.kc, kr2, update_idxs_tensor=pos_t)
        _d(self.dev, 'kc_upd')
        ttnn.experimental.paged_update_cache(self.vc, v2, update_idxs_tensor=pos_t)
        _d(self.dev, 'cache')
        ttnn.deallocate(kr2); ttnn.deallocate(v2)
        a = ttnn.transformer.scaled_dot_product_attention_decode(
            qr, self.kc, self.vc, cur_pos_tensor=pos_t, scale=1.0 / math.sqrt(self.hd),
            program_config=self.sdpa_cfg, compute_kernel_config=self.ck_sdpa, memory_config=DRAM)
        _d(self.dev, 'sdpa', a)
        ttnn.deallocate(qr)
        a_sh = ttnn.to_memory_config(a, ttnn.create_sharded_memory_config(
            shape=(32, self.hd), core_grid=self.batch_grid, strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True))
        _free(a, a_sh)
        ac = ttnn.experimental.nlp_concat_heads_decode(a_sh, num_heads=self.nh)
        _d(self.dev, 'concat', ac)
        ttnn.deallocate(a_sh)
        aci = ttnn.to_memory_config(ac, DRAM)
        _free(ac, aci)
        if aci.shape[2] != self.B:
            aci = ttnn.slice(aci, [0, 0, 0, 0], [1, 1, self.B, aci.shape[3]])
        o = self.lo(aci)
        ttnn.deallocate(aci)
        x = ttnn.add(x, o, memory_config=DRAM)
        ttnn.deallocate(o)
        h = rms4096(self.dev, x, self.n_post, self.ck_attn)
        g = self.lg(h)
        u = self.lu(h)
        ttnn.deallocate(h)
        gu = ttnn.multiply(u, g, input_tensor_b_activations=[ttnn.UnaryOpType.SILU], memory_config=DRAM)
        ttnn.deallocate(g); ttnn.deallocate(u)
        d = self.ld(gu)
        ttnn.deallocate(gu)
        x2 = ttnn.add(x, d, memory_config=DRAM)
        _d(self.dev, 'mlp', x2)
        ttnn.deallocate(d); ttnn.deallocate(x)
        return x2


L1_RESID = os.environ.get("MM3_L1_RESID", "1") == "1"


def _attn_l1(self, qkv, pos_t, rot, trans):
    """heads (from the sharded DS output) -> q/k norm -> rope -> cache -> SDPA decode -> concat heads (sharded)."""
    if QK_FUSED:        # one program: heads + q/k RMSNorm + rope, q / k / v written into the SDPA / cache-update layouts
        import mm3_kern
        if not hasattr(self, "_qk_w"):
            wt = lambda n: to_dev(host(n).float().reshape(-1)[:128].reshape(1, 1, 1, 128).expand(1, 1, 32, 128).to(torch.bfloat16), self.dev)  # noqa: E731
            self._qk_w = (wt(self.n_q), wt(self.n_k))
            if "ones" not in _RMS:
                _RMS["ones"] = to_dev(torch.ones(1, 1, 32, 32).to(torch.bfloat16), self.dev)
        B = self.B
        qr, kr2, v2 = mm3_kern.qk_pre(self.dev, qkv, self._qk_w[0], self._qk_w[1], rot[0], rot[1], trans, _RMS["ones"],
                                      self.nh, self.nkv, ((1, B, self.nh, self.hd), (1, B, self.nkv, self.hd), (1, B, self.nkv, self.hd)),
                                      (rot[0].memory_config(), self.kv_mem, self.kv_mem2))
        ttnn.deallocate(qkv)
        ttnn.experimental.paged_fused_update_cache(self.kc, kr2, self.vc, v2, update_idxs_tensor=pos_t)
        ttnn.deallocate(kr2); ttnn.deallocate(v2)
        return _attn_sdpa(self, qr, pos_t)
    q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(qkv, num_heads=self.nh, num_kv_heads=self.nkv,
                                                            memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
    ttnn.deallocate(qkv)
    if PROBE_SKIP_QK:     # timing probe only (wrong maths): the upper bound of a fused heads + q/k norm + rope kernel
        qr = ttnn.to_memory_config(q, rot[0].memory_config())
        kr = ttnn.to_memory_config(k, rot[0].memory_config())
        _free(q, qr); _free(k, kr)
    else:
        qi = ttnn.to_memory_config(q, DRAM)
        ki = ttnn.to_memory_config(k, DRAM)
        _free(q, qi); _free(k, ki)
        qn = ttnn.rms_norm(qi, epsilon=1e-6, weight=self.n_q, compute_kernel_config=self.ck_attn)
        kn = ttnn.rms_norm(ki, epsilon=1e-6, weight=self.n_k, compute_kernel_config=self.ck_attn)
        ttnn.deallocate(qi); ttnn.deallocate(ki)
        qs = ttnn.to_memory_config(qn, rot[0].memory_config())
        ks = ttnn.to_memory_config(kn, rot[0].memory_config())
        _free(qn, qs); _free(kn, ks)
        qr = ttnn.experimental.rotary_embedding_llama(qs, rot[0], rot[1], trans, is_decode_mode=True)
        kr = ttnn.experimental.rotary_embedding_llama(ks, rot[0], rot[1], trans, is_decode_mode=True)
        ttnn.deallocate(qs); ttnn.deallocate(ks)
    kr2 = ttnn.to_memory_config(kr, self.kv_mem)
    if FUSED_KV_UPDATE:
        v2 = ttnn.to_memory_config(v, self.kv_mem2)
        _free(kr, kr2); _free(v, v2)
        ttnn.experimental.paged_fused_update_cache(self.kc, kr2, self.vc, v2, update_idxs_tensor=pos_t)
    else:
        v2 = ttnn.to_memory_config(v, self.kv_mem)
        _free(kr, kr2); _free(v, v2)
        ttnn.experimental.paged_update_cache(self.kc, kr2, update_idxs_tensor=pos_t)
        ttnn.experimental.paged_update_cache(self.vc, v2, update_idxs_tensor=pos_t)
    ttnn.deallocate(kr2); ttnn.deallocate(v2)
    return _attn_sdpa(self, qr, pos_t)


def _attn_sdpa(self, qr, pos_t):
    a = ttnn.transformer.scaled_dot_product_attention_decode(
        qr, self.kc, self.vc, cur_pos_tensor=pos_t, scale=1.0 / math.sqrt(self.hd),
        program_config=self.sdpa_cfg, compute_kernel_config=self.ck_sdpa, memory_config=DRAM)
    ttnn.deallocate(qr)
    a_sh = ttnn.to_memory_config(a, ttnn.create_sharded_memory_config(
        shape=(32, self.hd), core_grid=self.batch_grid, strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True))
    _free(a, a_sh)
    ac = ttnn.experimental.nlp_concat_heads_decode(a_sh, num_heads=self.nh)
    ttnn.deallocate(a_sh)
    return ac


def _rows(t, B):
    return t if t.shape[2] == B else ttnn.reshape(t, (1, 1, B, t.shape[3]), (1, 1, 32, t.shape[3]))


def _call_l1(self, x, pos_t, rot, trans):
    MEM = _rms_mem()
    xs = ttnn.to_memory_config(x, MEM)
    h = rms4096(self.dev, xs, self.n_in, self.ck_attn)
    qkv = self.lqkv(h, out_mem=None)
    ttnn.deallocate(h)
    ac = _attn_l1(self, qkv, pos_t, rot, trans)
    if TP > 1:      # row-parallel o: partial sums -> all-reduce (interleaved DRAM), then back into the residual layout
        op = self.lo(ac, out_mem=DRAM)
        o = _rows(allreduce(op), self.B)
        ttnn.deallocate(op)
    else:
        o = _rows(self.lo(ac, out_mem=None), self.B)
    ttnn.deallocate(ac)
    x1 = ttnn.add(xs, o, memory_config=MEM)
    ttnn.deallocate(o)
    if xs.buffer_address() != x.buffer_address():
        ttnn.deallocate(xs)
    h = rms4096(self.dev, x1, self.n_post, self.ck_attn)
    g = self.lg(h, out_mem=None)
    u = self.lu(h, out_mem=None)
    ttnn.deallocate(h)
    gu = ttnn.multiply(u, g, input_tensor_b_activations=[ttnn.UnaryOpType.SILU], memory_config=g.memory_config())
    ttnn.deallocate(g); ttnn.deallocate(u)
    if TP > 1:
        dp = self.ld(gu, out_mem=DRAM)
        d = _rows(allreduce(dp), self.B)
        ttnn.deallocate(dp)
    else:
        d = _rows(self.ld(gu, out_mem=None), self.B)
    ttnn.deallocate(gu)
    x2 = ttnn.add(x1, d, memory_config=MEM)
    ttnn.deallocate(d); ttnn.deallocate(x1)
    return x2


TTBackboneLayer._call_l1 = _call_l1


def _cat_rows(parts):
    return parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)


def layer_prefill_row(lay, x, b, cos, sin, trans):
    """One CFG row's prompt through one backbone layer (x [1,1,Pp,4096], Pp a multiple of 32): the DRAM-sharded
    linears in 32-row chunks, full causal SDPA, K/V written to the cache rows of batch b."""
    Pp = x.shape[2]
    n = Pp // 32
    ch = lambda t, c: ttnn.slice(t, [0, 0, 32 * c, 0], [1, 1, 32 * (c + 1), t.shape[3]])  # noqa: E731
    h = ttnn.rms_norm(x, epsilon=1e-6, weight=lay.n_in, compute_kernel_config=lay.ck_attn)
    qkv = _cat_rows([lay.lqkv(ch(h, c)) for c in range(n)])
    ttnn.deallocate(h)
    q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=lay.nh, num_kv_heads=lay.nkv, transpose_k_heads=False,
                                                     memory_config=DRAM)
    ttnn.deallocate(qkv)
    qn = ttnn.rms_norm(q, epsilon=1e-6, weight=lay.n_q, compute_kernel_config=lay.ck_attn)
    kn = ttnn.rms_norm(k, epsilon=1e-6, weight=lay.n_k, compute_kernel_config=lay.ck_attn)
    ttnn.deallocate(q); ttnn.deallocate(k)
    qr = ttnn.experimental.rotary_embedding_llama(qn, cos, sin, trans, is_decode_mode=False)
    kr = ttnn.experimental.rotary_embedding_llama(kn, cos, sin, trans, is_decode_mode=False)
    ttnn.deallocate(qn); ttnn.deallocate(kn)
    kf = ttnn.typecast(kr, lay.kc.dtype) if lay.kc.dtype != kr.dtype else kr
    vf = ttnn.typecast(v, lay.vc.dtype) if lay.vc.dtype != v.dtype else v
    ttnn.fill_cache(lay.kc, kf, b)
    ttnn.fill_cache(lay.vc, vf, b)
    if kf is not kr:
        ttnn.deallocate(kf); ttnn.deallocate(vf)
    a = ttnn.transformer.scaled_dot_product_attention(qr, kr, v, is_causal=True, scale=1.0 / math.sqrt(lay.hd),
                                                      compute_kernel_config=lay.ck_attn)
    ttnn.deallocate(qr); ttnn.deallocate(kr); ttnn.deallocate(v)
    ac = ttnn.experimental.nlp_concat_heads(a, memory_config=DRAM)
    ttnn.deallocate(a)
    o = _cat_rows([lay.lo(ch(ac, c)) for c in range(n)])
    ttnn.deallocate(ac)
    if TP > 1:
        o_ = allreduce(o); ttnn.deallocate(o); o = o_
    x1 = ttnn.add(x, o, memory_config=DRAM)
    ttnn.deallocate(o)
    h = ttnn.rms_norm(x1, epsilon=1e-6, weight=lay.n_post, compute_kernel_config=lay.ck_attn)
    ds = []
    for c in range(n):
        hc = ch(h, c)
        g = lay.lg(hc)
        u = lay.lu(hc)
        gu = ttnn.multiply(u, g, input_tensor_b_activations=[ttnn.UnaryOpType.SILU], memory_config=DRAM)
        ttnn.deallocate(g); ttnn.deallocate(u)
        ds.append(lay.ld(gu))
        ttnn.deallocate(gu)
    ttnn.deallocate(h)
    d = _cat_rows(ds)
    if TP > 1:
        d_ = allreduce(d); ttnn.deallocate(d); d = d_
    x2 = ttnn.add(x1, d, memory_config=DRAM)
    ttnn.deallocate(d); ttnn.deallocate(x1)
    return x2


def rope_setup(dev, B, max_seq, theta=1e6):
    return RotarySetup(dev, batch_size=B, head_dim=128, max_seq_len=max_seq, rope_theta=theta, rope_scaling=None)


def pos_tensors(dev, rope, pos: int, B: int):
    """cur_pos int32 [B] and the rotary index tensor for the same position (all rows equal)."""
    pt = ttnn.from_torch(torch.full((B,), pos, dtype=torch.int32), dtype=ttnn.int32, device=dev)
    rot_idx = rope.get_rot_idxs(torch.full((B,), pos, dtype=torch.int64))
    return pt, rot_idx
