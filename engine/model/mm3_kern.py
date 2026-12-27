# SPDX-License-Identifier: Apache-2.0
"""mm3 (Exit the Moat Ep6): wrappers for the custom MiniMax-Music3 DiT kernels (ttnn.generic_op, JIT-compiled)."""
from __future__ import annotations

import os

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
BF16 = ttnn.bfloat16
TILE = ttnn.TILE_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
_CACHE = {}


def _ta(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def rope_split(dev, qkv, cos, sin, B=2, NH=32, copyonly=0, ncores=None):
    """qkv [B,1,S,3*NH*64] (or [1,1,B*S,...]) bf16 TILE -> q, k (rotated), v [B, NH, S, 64] bf16 TILE, one program.
    cos / sin [1,1,S,64] bf16 TILE in the permuted head-dim layout (pairs j, j+32)."""
    S = qkv.shape[-2] if qkv.shape[0] == B else qkv.shape[-2] // B
    MT, NT, RB = B * S // 32, qkv.shape[-1] // 32, S // 32
    items = 3 * NH * MT
    key = ("rsplit", MT, NT, NH, RB, ncores)
    g = dev.compute_with_storage_grid_size()
    if key not in _CACHE:
        ncores = ncores or g.x * g.y
        per = -(-items // ncores)
        per = -(-per // 4) * 4            # whole BATCH groups per core: CB batches never straddle the wrap point
        nc = -(-items // per)
        cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        work = [(c, i * per, min(per, items - i * per)) for i, c in enumerate(cores)]
        _CACHE[key] = (crs, work)
    crs, work = _CACHE[key]
    mk = lambda: ttnn.allocate_tensor_on_device(ttnn.Shape([B, NH, S, 64]), BF16, TILE, dev, DRAM)  # noqa: E731
    q, k, v = mk(), mk(), mk()
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    ccfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * 64      # FPU products read srcA / srcB
    tb = 2048
    cb = lambda i, n: ttnn.CBDescriptor(total_size=tb * n, core_ranges=crs, format_descriptors=[  # noqa: E731
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=BF16, page_size=tb)])
    cbs = [cb(0, 16), cb(1, 4), cb(2, 4), cb(3, 16), cb(16, 16)]
    rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, i0, n in work:
        rrt[c.x][c.y] = [i0, n, qkv.buffer_address(), cos.buffer_address(), sin.buffer_address()]
        wrt[c.x][c.y] = [i0, n, q.buffer_address(), k.buffer_address(), v.buffer_address()]
        crt[c.x][c.y] = [i0, n]
    kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
        kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    kernels = [kd("rsplit_reader.cpp", [MT, NT, NH, RB] + _ta(qkv) + _ta(cos) + _ta(sin), rrt, ttnn.ReaderConfigDescriptor()),
               kd("rsplit_writer.cpp", [MT, NH, RB] + _ta(q) + _ta(k) + _ta(v), wrt, ttnn.WriterConfigDescriptor()),
               kd("rsplit_compute.cpp", [MT, NH, RB, copyonly], crt, ccfg)]
    ttnn.generic_op([qkv, cos, sin, q, k, v], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return q, k, v


def head_split(dev, qkv, B, NH, HD, G=None, ncores=None):
    """qkv [1,1,B*S,3*NH*HD] (or [B,1,S,...]) bf16 TILE -> q, k, v [B, NH, S, HD], no rope; reader + writer only
    (kernels/hsplit_*.cpp), bit-exact vs nlp_create_qkv_heads (no transpose)."""
    S = qkv.shape[-2] if qkv.shape[0] == B else qkv.shape[-2] // B
    MT, NT, RB, HT = B * S // 32, qkv.shape[-1] // 32, S // 32, HD // 32
    NH_out, HD_out = NH, HD
    if G is None:
        G = HT                          # finer items measured slower (41 vs 22 us, depth shape)
    if RB == 1 and G < HT:          # with one row tile per sequence a head's tile groups are "virtual heads": same pages
        NH, HT = NH * (HT // G), G
    items = 3 * NH * MT
    gs = dev.compute_with_storage_grid_size()
    key = ("hsplit", MT, NT, NH, HT, RB, ncores)
    if key not in _CACHE:
        ncores = ncores or gs.x * gs.y
        per = -(-items // ncores)
        nc = -(-items // per)
        cores = [ttnn.CoreCoord(i % gs.x, i // gs.x) for i in range(nc)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        _CACHE[key] = (crs, [(c, i * per, min(per, items - i * per)) for i, c in enumerate(cores)])
    crs, work = _CACHE[key]
    mk = lambda: ttnn.allocate_tensor_on_device(ttnn.Shape([B, NH_out, S, HD_out]), BF16, TILE, dev, DRAM)  # noqa: E731
    q, k, v = mk(), mk(), mk()
    cbs = [ttnn.CBDescriptor(total_size=2048 * HT * 3, core_ranges=crs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=BF16, page_size=2048)])]
    rrt, wrt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, i0, n in work:
        rrt[c.x][c.y] = [i0, n, qkv.buffer_address()]
        wrt[c.x][c.y] = [i0, n, q.buffer_address(), k.buffer_address(), v.buffer_address()]

    def kd(src, ct, rt, cfg):
        return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                     core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    kernels = [kd("hsplit_reader.cpp", [NT, NH, HT] + _ta(qkv), rrt, ttnn.ReaderConfigDescriptor()),
               kd("hsplit_writer.cpp", [NH, HT, RB] + _ta(q) + _ta(k) + _ta(v), wrt, ttnn.WriterConfigDescriptor())]
    ttnn.generic_op([qkv, q, k, v], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return q, k, v


def ar_residual(dev, g, r, ncores=8):
    """r + sum of the NP partials in g (the all_gather output [1, NP, 32, W]), written in r's layout (kernels/arres_*):
    the all-reduce tail (fast_reduce_nc) and the residual add as one program, fp32 sums rounded once."""
    NP, WT = g.shape[1], g.shape[-1] // 32
    gs = dev.compute_with_storage_grid_size()
    key = ("arres", NP, WT, ncores)
    if key not in _CACHE:
        per = -(-WT // ncores)
        nc = -(-WT // per)
        cores = [ttnn.CoreCoord(i % gs.x, i // gs.x) for i in range(nc)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        _CACHE[key] = (crs, [(c, i * per, min(per, WT - i * per)) for i, c in enumerate(cores)])
    crs, work = _CACHE[key]
    out = ttnn.allocate_tensor_on_device(r.shape, BF16, TILE, dev, r.memory_config())
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[0] = modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg.unpack_to_dest_mode = modes

    def cb(i, n):
        return ttnn.CBDescriptor(total_size=2048 * n, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=BF16, page_size=2048)])
    pm = max(n for _, _, n in work)
    cbs = [cb(0, NP * pm), cb(1, pm), cb(16, pm)]
    rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, i0, n in work:
        rrt[c.x][c.y] = [i0, n, g.buffer_address(), r.buffer_address()]
        wrt[c.x][c.y] = [i0, n, out.buffer_address()]
        crt[c.x][c.y] = [i0, n]

    def kd(src, ct, rt, cfg):
        return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                     core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    kernels = [kd("arres_reader.cpp", [WT, NP] + _ta(g) + _ta(r), rrt, ttnn.ReaderConfigDescriptor()),
               kd("arres_writer.cpp", _ta(out), wrt, ttnn.WriterConfigDescriptor()),
               kd("arres_compute.cpp", [NP], crt, ccfg)]
    ttnn.generic_op([g, r, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def qk_pre(dev, qkv, wq, wk, cos, sin, trans, ones, nh, nkv, shapes, mems, B=2, x0=0, y0=9):
    """Fused decode attention pre-step (kernels/qkpre_*): qkv (DS output, width-sharded) -> q (normed, roped), k
    (normed, roped), v in the decode heads layout, written into mems = (q, k, v) memory configs with logical shapes
    `shapes`. 3 * B cores in row y0 from column x0: q cores, k cores, v cores (one per CFG row)."""
    import struct
    f32 = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]  # noqa: E731
    roles = ((0, nh, 0), (1, nkv, nh * 4), (2, nkv, (nh + nkv) * 4))
    outs = [ttnn.allocate_tensor_on_device(ttnn.Shape(list(shapes[i])), BF16, TILE, dev, mems[i]) for i in range(3)]
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0 + i, y0), ttnn.CoreCoord(x0 + i, y0)) for i in range(3 * B)])

    def cb(i, n, dt=BF16):
        ps = 4096 if dt == ttnn.float32 else 2048
        return ttnn.CBDescriptor(total_size=ps * n, core_ranges=allc, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])
    F = ttnn.float32
    cbs = [cb(0, 4), cb(1, 4), cb(2, 8), cb(3, 1), cb(4, 1), cb(5, 4), cb(16, 4),
           cb(24, 4, F), cb(25, 1, F), cb(26, 4, F), cb(27, 4, F), cb(28, 4, F)]
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    kernels = []
    for role, nhp, off in roles:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0 + role * B + b, y0), ttnn.CoreCoord(x0 + role * B + b, y0))
                                 for b in range(B)])
        w = wq if role == 0 else wk
        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for b in range(B):
            cx, cy = x0 + role * B + b, y0
            rrt[cx][cy] = [b, qkv.buffer_address(), w.buffer_address(), cos.buffer_address(), sin.buffer_address(),
                           trans.buffer_address(), ones.buffer_address()]
            wrt[cx][cy] = [b, outs[role].buffer_address()]
            crt[cx][cy] = []

        def kd(src, ct, rt, cfg):
            return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                         core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
        kernels.append(kd("qkpre_reader.cpp", [role, nhp, off] + _ta(qkv) + _ta(w) + _ta(cos) + _ta(sin) + _ta(trans) + _ta(ones),
                          rrt, ttnn.ReaderConfigDescriptor()))
        kernels.append(kd("qkpre_writer.cpp", [16 if role < 2 else 5] + _ta(outs[role]), wrt, ttnn.WriterConfigDescriptor()))
        if role < 2:
            kernels.append(kd("qkpre_compute.cpp", [f32(1.0 / 128), f32(1e-6)], crt, ccfg))
    ttnn.generic_op([qkv, wq, wk, cos, sin, trans, ones] + outs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return outs


def depth_draw(dev, g, n, out=None, K=50, core=(0, 8), probe=0):
    """The depth code draw in one program (kernels/dsamp_*): top-K mask by the guided logits g, + noise n, argmax.
    g, n: [1, 1, 1, W] fp32 TILE. Returns a [1, 1] uint32 ROW_MAJOR index tensor (as ttnn.argmax + reshape)."""
    WT = g.shape[-1] // 32
    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, DRAM)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*core), ttnn.CoreCoord(*core))])
    F = ttnn.float32
    cb = lambda i, n_, ps, dt=F: ttnn.CBDescriptor(total_size=ps * n_, core_ranges=crs, format_descriptors=[  # noqa: E731
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])
    cbs = [cb(0, 1, 4096), cb(1, 1, 4096), cb(3, 1, 4 * 64), cb(16, 1, 4096)]
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[0] = modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg.unpack_to_dest_mode = modes
    rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rrt[core[0]][core[1]] = [g.buffer_address(), n.buffer_address()]
    wrt[core[0]][core[1]] = [out.buffer_address()]
    crt[core[0]][core[1]] = []

    def kd(src, ct, rt, cfg):
        return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                     core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    kernels = [kd("dsamp_reader.cpp", [WT] + _ta(g) + _ta(n), rrt, ttnn.ReaderConfigDescriptor()),
               kd("dsamp_writer.cpp", [K, probe] + _ta(out), wrt, ttnn.WriterConfigDescriptor()),
               kd("dsamp_compute.cpp", [], crt, ccfg)]
    ttnn.generic_op([g, n, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def page_copy(dev, src, shape, mem, ncores=16, batch=8):
    """A new tensor of `shape` in `mem` (interleaved or sharded) holding src's tile pages in the same order
    (kernels/pcopy.cpp). For [1, NH, 32, HD] -> [1, 1, 32, NH * HD] this is concat heads, bit-exact."""
    tiles = 1
    for d in list(src.shape)[:-2]:
        tiles *= d
    tiles *= (src.shape[-2] // 32) * (src.shape[-1] // 32)
    gs = dev.compute_with_storage_grid_size()
    key = ("pcopy", tiles, ncores, batch)
    if key not in _CACHE:
        per = -(-tiles // ncores)
        nc = -(-tiles // per)
        cores = [ttnn.CoreCoord(i % gs.x, i // gs.x) for i in range(nc)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        _CACHE[key] = (crs, [(c, i * per, min(per, tiles - i * per)) for i, c in enumerate(cores)])
    crs, work = _CACHE[key]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), BF16, TILE, dev, mem)
    cbs = [ttnn.CBDescriptor(total_size=2048 * batch, core_ranges=crs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=BF16, page_size=2048)])]
    rt = ttnn.RuntimeArgs()
    for c, i0, n in work:
        rt[c.x][c.y] = [i0, n, src.buffer_address(), out.buffer_address()]
    k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/pcopy.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                              core_ranges=crs, compile_time_args=[batch] + _ta(src) + _ta(out), runtime_args=rt,
                              config=ttnn.ReaderConfigDescriptor())
    ttnn.generic_op([src, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
    return out


def glu(dev, g, v, dtype=ttnn.bfloat8_b, batch=8, approx=False):
    """silu(g) * v for two same-shape interleaved TILE tensors, one program (kernels/glu_*.cpp)."""
    shp = list(g.shape)
    tiles = 1
    for d in shp[:-2]:
        tiles *= d
    tiles *= (shp[-2] // 32) * (shp[-1] // 32)
    gs = dev.compute_with_storage_grid_size()
    key = ("glu", tiles, batch)
    if key not in _CACHE:
        ncores = gs.x * gs.y
        per = -(-tiles // ncores)
        per = -(-per // batch) * batch
        nc = -(-tiles // per)
        cores = [ttnn.CoreCoord(i % gs.x, i // gs.x) for i in range(nc)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        _CACHE[key] = (crs, [(c, i * per, min(per, tiles - i * per)) for i, c in enumerate(cores)])
    crs, work = _CACHE[key]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shp), dtype, TILE, dev, DRAM)
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=approx)

    def cb(i, dt):
        ts = 1088 if dt == ttnn.bfloat8_b else 2048
        return ttnn.CBDescriptor(total_size=ts * 2 * batch, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ts)])
    cbs = [cb(0, g.dtype), cb(1, v.dtype), cb(16, dtype)]
    rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, i0, n in work:
        rrt[c.x][c.y] = [i0, n, g.buffer_address(), v.buffer_address()]
        wrt[c.x][c.y] = [i0, n, out.buffer_address()]
        crt[c.x][c.y] = [i0, n]

    def kd(src, ct, rt, cfg):
        return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                     core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    kernels = [kd("glu_reader.cpp", [batch] + _ta(g) + _ta(v), rrt, ttnn.ReaderConfigDescriptor()),
               kd("glu_writer.cpp", [batch] + _ta(out), wrt, ttnn.WriterConfigDescriptor()),
               kd("glu_compute.cpp", [batch], crt, ccfg)]
    ttnn.generic_op([g, v, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out
