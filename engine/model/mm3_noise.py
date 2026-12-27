# SPDX-License-Identifier: Apache-2.0
"""sglang's seeded Gumbel noise (multinomial_with_seed: murmur3(seed, pos, col) -> -log(-log u)) computed on the card
(Exit the Moatt Ep6, worker mm3), for a ring of R frames at a time, as the bf16 hi + lo tables the frame trace reads.

Frame f's draw d (0 = c0, 1..7 = depth) uses pos = 8 f + d. Row j of the ring holds frame f0 + j; the host enqueues
`refresh(f0)` (one trace) every R/2 frames right before frame f0's trace, and resets the frame trace's ring index.
uint32 elementwise ops (wrap-around multiply, xor, logical shifts) are exact on Blackhole; the float part runs in fp32
on the SFPU (sglang: float64), so a draw can differ from sglang's in a near-tie.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import ttnn

U32 = ttnn.uint32
FP32 = ttnn.float32
BF16 = ttnn.bfloat16
TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
C1, C2, NN = 0xCC9E2D51, 0x1B873593, 0xE6546B64
M32 = (1 << 32) - 1


def _h_mix(h, k):
    k = (k * C1) & M32
    k = ((k << 15) | (k >> 17)) & M32
    k = (k * C2) & M32
    h ^= k
    h = ((h << 13) | (h >> 19)) & M32
    return (h * 5 + NN) & M32


def seed_prefix(seed: int) -> int:
    return _h_mix(_h_mix(0, seed & M32), (seed >> 32) & M32)


def col_key(ncols: int) -> np.ndarray:
    k = (np.arange(ncols, dtype=np.uint64) * np.uint64(C1)) & np.uint64(M32)
    k = ((k << np.uint64(15)) | (k >> np.uint64(17))) & np.uint64(M32)
    return ((k * np.uint64(C2)) & np.uint64(M32)).astype(np.uint32)


def _t(a, dev, dt=U32):
    return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(a).view(np.int32) if dt == U32 else a), dtype=dt,
                           layout=TILE, device=dev, memory_config=DRAM)


class NoiseRing:
    def __init__(self, dev, widths, R=256):
        self.dev, self.R, self.widths = dev, R, widths
        self.kc = {w: _t(np.broadcast_to(col_key(w)[None, None, None], (1, 1, R, w)), dev) for w in set(widths)}
        self.jrow = {w: _t(np.broadcast_to(np.arange(R, dtype=np.uint32)[None, None, :, None], (1, 1, R, w)), dev)
                     for w in set(widths)}
        self.f0 = ttnn.from_torch(torch.zeros(1, 1, 32, 32, dtype=torch.int32), dtype=U32, layout=TILE, device=dev)
        self.h0 = ttnn.from_torch(torch.zeros(1, 1, 32, 32, dtype=torch.int32), dtype=U32, layout=TILE, device=dev)
        z = lambda w: ttnn.zeros([R, w], dtype=BF16, layout=RM, device=dev, memory_config=DRAM)  # noqa: E731
        self.hi = [z(w) for w in widths]
        self.lo = [z(w) for w in widths]
        # all draws of a frame in one row (one lookup per frame instead of one per draw; same values, bit-exact)
        self.merged = os.environ.get("MM3_NOISE_MERGED", "1") == "1"
        if self.merged:
            self.hiall, self.loall = z(sum(widths)), z(sum(widths))
            self.offs = [sum(widths[:d]) for d in range(len(widths))]
        self.trace = None
        self.cst = {v: self._const(v) for v in (8, C1, C2, 5, NN, 16, 0x85EBCA6B, 0xC2B2AE35, 1, 2, 3, 4, 6, 7)}

    def _const(self, v):
        t = torch.full((1, 1, 32, 32), v if v < 2 ** 31 else v - 2 ** 32, dtype=torch.int32)
        full = ttnn.from_torch(t, dtype=U32, layout=TILE, device=self.dev)
        return ttnn.slice(full, [0, 0, 0, 0], [1, 1, 1, 1])

    def set_seed(self, sseed):
        h0 = seed_prefix(sseed)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1, 32, 32), h0, dtype=torch.int64).to(torch.int32)
                                                        if h0 < 2 ** 31 else torch.full((1, 1, 32, 32), h0 - 2 ** 32, dtype=torch.int32),
                                                        dtype=U32, layout=TILE), self.h0)

    def set_f0(self, f0):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1, 32, 32), f0, dtype=torch.int32), dtype=U32, layout=TILE),
                                        self.f0)

    @staticmethod
    def _rotl(x, r):
        a = ttnn.bitwise_left_shift(x, r)
        b = ttnn.bitwise_right_shift(x, 32 - r)
        o = ttnn.bitwise_or(a, b)
        ttnn.deallocate(a); ttnn.deallocate(b)
        return o

    def _scalar(self, t, w):
        """The scalar in tile [0,0] of t broadcast to [1,1,R,w] (row and column broadcast of a 1x1 slice)."""
        s = ttnn.slice(t, [0, 0, 0, 0], [1, 1, 1, 1])
        return s

    def _gumbel(self, d, w):
        R = self.R
        f0 = self._scalar(self.f0, w)
        h0 = self._scalar(self.h0, w)
        c = self.cst
        pos = ttnn.add(self.jrow[w], f0)                       # frame index f0 + j
        pos = ttnn.multiply(pos, c[8])
        if d:
            pos = ttnn.add(pos, c[d])
        k = ttnn.multiply(pos, c[C1])
        k = self._rotl(k, 15)
        k = ttnn.multiply(k, c[C2])
        h = ttnn.bitwise_xor(k, h0)
        h = self._rotl(h, 13)
        h = ttnn.add(ttnn.multiply(h, c[5]), c[NN])
        h = ttnn.bitwise_xor(h, self.kc[w])                    # the column block (pre-mixed constant)
        h = self._rotl(h, 13)
        h = ttnn.add(ttnn.multiply(h, c[5]), c[NN])
        h = ttnn.bitwise_xor(h, c[16])
        h = ttnn.bitwise_xor(h, ttnn.bitwise_right_shift(h, 16))
        h = ttnn.multiply(h, c[0x85EBCA6B])
        h = ttnn.bitwise_xor(h, ttnn.bitwise_right_shift(h, 13))
        h = ttnn.multiply(h, c[0xC2B2AE35])
        h = ttnn.bitwise_xor(h, ttnn.bitwise_right_shift(h, 16))
        u = ttnn.multiply(ttnn.typecast(h, FP32), 1.0 / 4294967295.0)
        lu = ttnn.clamp(ttnn.log(u), -3.0e38, -(2.0 ** -32))
        g = ttnn.neg(ttnn.log(ttnn.neg(lu)))
        hi = ttnn.typecast(g, BF16)
        lo = ttnn.typecast(ttnn.subtract(g, ttnn.typecast(hi, FP32)), BF16)
        return hi, lo

    def compute(self):
        for d, w in enumerate(self.widths):
            hi, lo = self._gumbel(d, w)
            hr = ttnn.reshape(ttnn.to_layout(hi, RM), (self.R, w))
            lr = ttnn.reshape(ttnn.to_layout(lo, RM), (self.R, w))
            ttnn.copy(hr, self.hi[d]); ttnn.copy(lr, self.lo[d])
            ttnn.deallocate(hi); ttnn.deallocate(lo)
        if self.merged:
            for src, dst in ((self.hi, self.hiall), (self.lo, self.loall)):
                cat = ttnn.concat(src, dim=1)
                ttnn.copy(cat, dst)
                ttnn.deallocate(cat)

    def capture(self):
        ttnn.synchronize_device(self.dev)
        self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.compute()
        ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)

    def refresh(self, f0):
        self.set_f0(f0)
        if self.trace is not None:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=False)
        else:
            self.compute()
