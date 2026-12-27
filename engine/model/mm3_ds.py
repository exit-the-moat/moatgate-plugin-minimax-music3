# SPDX-License-Identifier: Apache-2.0
"""DRAM-sharded decode matmuls (the tt_transformers recipe) for MiniMax-Music3's small-M linears (Ep6, mm3).

Weights width-sharded over the 8 DRAM banks, activations width-sharded in L1 over NC worker cores; each worker reads
its own weight slice from its nearest bank. MM3_DS=0 falls back to plain ttnn.linear.
"""
from __future__ import annotations

import math
import os

import torch
import ttnn

USE = os.environ.get("MM3_DS", "1") == "1"
FID = os.environ.get("MM3_DS_FID", "LoFi")      # BFP8 weights: LoFi reads them at full bandwidth (gated by PCC)


def _grid(nc, gx=11, gy=10):
    for y in range(1, gy + 1):
        if nc % y == 0 and nc // y <= gx:
            return ttnn.CoreGrid(y=y, x=nc // y)
    raise ValueError(nc)


class DSLinear:
    def __init__(self, dev, w_tt, k, n, m=32, ck=None, act=None, out_dtype=ttnn.bfloat16, nc=None):
        """w_tt: the [k, n] weight already on the card (interleaved, any tile dtype); re-sharded here."""
        self.dev, self.k, self.n, self.m, self.ck, self.out_dtype, self.act = dev, k, n, m, ck, out_dtype, act
        if USE and w_tt.dtype == ttnn.bfloat8_b:
            self.ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, FID),
                                                             fp32_dest_acc_en=True, packer_l1_acc=True)
        self.w = w_tt
        self.ok = USE and k % 32 == 0 and n % 256 == 0
        if not self.ok:
            return
        kt, nt = k // 32, n // 32
        if nc is None:
            nc = next((c for c in (32, 64, 48, 96, 16) if kt % c == 0 and nt % c == 0), None)
        if nc is None:
            self.ok = False
            return
        dg = dev.dram_grid_size()
        dram = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dg.x - 1, dg.y - 1))})
        wmem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                 ttnn.ShardSpec(dram, (k, n // dg.x), ttnn.ShardOrientation.ROW_MAJOR))
        self.w = ttnn.to_memory_config(w_tt, wmem)
        ttnn.deallocate(w_tt)
        g = _grid(nc)
        mp = max(32, (m + 31) // 32 * 32)
        self.amem = ttnn.create_sharded_memory_config((mp, k // nc), g, ttnn.ShardStrategy.WIDTH,
                                                      ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
        self.omem = ttnn.create_sharded_memory_config((mp, n // nc), g, ttnn.ShardStrategy.WIDTH,
                                                      ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
        ibw = kt // nc
        while ibw > 8 and ibw % 2 == 0:
            ibw //= 2
        fa = None
        if act == "silu":
            fa = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
        self.pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=ibw, per_core_M=mp // 32, per_core_N=n // 32 // nc, fused_activation=fa)

    def __call__(self, x, out_mem=ttnn.DRAM_MEMORY_CONFIG):
        if not self.ok:
            return ttnn.linear(x, self.w, dtype=self.out_dtype, memory_config=out_mem, compute_kernel_config=self.ck,
                               activation=self.act)
        xs = ttnn.to_memory_config(x, self.amem)
        y = ttnn.linear(xs, self.w, program_config=self.pc, memory_config=self.omem, dtype=self.out_dtype,
                        compute_kernel_config=self.ck)
        if xs.buffer_address() != x.buffer_address():
            ttnn.deallocate(xs)
        if out_mem is None:
            return y
        yi = ttnn.to_memory_config(y, out_mem)
        ttnn.deallocate(y)
        return yi
