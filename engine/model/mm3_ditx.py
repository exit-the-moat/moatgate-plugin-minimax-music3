# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Music3 acoustic stage fully on the card (Exit the Moat Ep6, worker mm3): condition from the on-card frame
buffer, the 30 Euler steps with CFG + the overlap blend (one trace per step), DAV, and the final 44.1 -> 32 kHz
resample as a polyphase matmul. Host per window: 30 execute_trace calls + one noise upload; per song: one wave read.

Every window runs at the full 200-frame shape (NP = 704 token rows): a shorter last window is masked (keys beyond
its latents) and its condition rows are zero; row-wise ops make the real rows identical to an exact-length run.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
import ttnn

import mm3_tt as T
from mm3_tt import BF16, FP32, BFP8, TILE, RM, DRAM, ckc, wget
import mm3_dit as D

NP = D.DIT_NP
TPAD = 224           # frames per window, padded to a tile multiple
LFULL = 689
OV = 172


def cpu(t, dev, dtype=BF16, layout=TILE):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=DRAM)


def mel_len(T_):
    return max(1, int(T_ * 44100 / 24000 * 960 / 512))


def nearest_index(T_, L):
    src = torch.arange(T_, dtype=torch.float32)[None, None]
    return F.interpolate(src, size=L, mode="nearest")[0, 0].long()


class Acoustic:
    def __init__(self, dev, dit: D.TTDiT, dav, wdt=None, log=print):
        self.dev, self.dit, self.dav, self.log = dev, dit, dav, log
        wdt = wdt or T.WDT
        st = None
        # condition conv k3 (cond_layer_scale folded in): [4096, 3*2048], bias [1, 2048]
        def lcw():
            w = dit.lc_w * dit.cond_scale                                    # [2048, 4096, 3]
            return torch.cat([w[:, :, 0].T, w[:, :, 1].T, w[:, :, 2].T], 1)
        self.wlc = wget(dev, "cond.lc", lcw, wdt)
        self.blc = cpu(dit.lc_b.reshape(1, 1, 1, -1).to(torch.bfloat16), dev)
        sm = torch.zeros(1, 1, TPAD, TPAD); sp = torch.zeros(1, 1, TPAD, TPAD)
        for t in range(1, TPAD):
            sm[0, 0, t, t - 1] = 1.0                                         # row t <- frame t-1
            sp[0, 0, t - 1, t] = 1.0                                         # row t-1 <- frame t
        self.Sm, self.Sp = sm, sp                                            # host; masked per window length
        self.ck4 = ckc(dev, ttnn.MathFidelity.HiFi4, True)
        # constant one-hot column block for the timestep row (col 128 = 1 at row 0)
        oh = torch.zeros(1, 1, NP, 32); oh[0, 0, 0, 0] = 1.0
        self.onehot = cpu(oh, dev)
        # overlap shift: rows 1..172 <- rows (L-344+1)..(L-172) of the previous full window
        sh = torch.zeros(1, 1, NP, NP)
        for j in range(OV):
            sh[0, 0, 1 + j, 1 + LFULL - 2 * OV + j] = 1.0
        self.Sh = cpu(sh, dev)
        # persistent per-window buffers (allocated before any capture)
        z = lambda *s, dt=BF16: ttnn.zeros(list(s), dtype=dt, layout=TILE, device=dev, memory_config=DRAM)  # noqa: E731
        self.x = z(1, 1, NP, 128, dt=FP32)          # latents at rows 1..L
        self.Cc = z(1, 1, NP, 2048)                 # cond row's window constant
        self.align = z(1, 1, NP, 2048)              # this window's condition (token rows)
        self.mask = z(1, 1, NP, NP)
        self.rowm = z(1, 1, NP, 128, dt=FP32)       # 1 on latent rows 1..L
        self.mo = z(1, 1, NP, 128, dt=FP32)         # overlap rows 1..left
        self.npr = z(1, 1, NP, 128, dt=FP32)        # noise prompt (overlap rows)
        self.lpr = z(1, 1, NP, 128, dt=FP32)        # latent prompt (overlap rows)
        self.fmask = z(1, 1, TPAD, 1, dt=FP32)
        self.gath = z(1, 1, NP, TPAD, dt=FP32)
        self.smt = cpu(self.Sm, dev, FP32)                 # shift matrices over the 224 padded frames
        self.spt = cpu(self.Sp, dev, FP32)
        mrest = torch.ones(1, 1, NP, 1); mrest[0, 0, 1:1 + OV] = 0.0
        self.mrest = cpu(mrest, dev, FP32)
        self.traces = None
        self._last_key = None
        self.ck = ckc(dev, ttnn.MathFidelity.HiFi4, True)

    # ---------------------------------------------------------------- per window (eager, once per window)
    def _set_shape(self, T_, first):
        """Window-shape constants into preallocated buffers (host copies only: no device allocation, no new program
        after the warm-up). Every window runs the T = 200 shapes; frames >= T_ are masked to zero."""
        key = (T_, first)
        if key == self._last_key:
            return
        L = mel_len(T_)
        fm = torch.zeros(1, 1, TPAD, 1); fm[0, 0, :T_] = 1.0
        idx = nearest_index(T_, L)
        g = torch.zeros(1, 1, NP, TPAD)
        g[0, 0, 1 + torch.arange(L), idx] = 1.0
        mk = torch.zeros(1, 1, NP, NP); mk[..., L + 1:] = -1e9
        rm = torch.zeros(1, 1, NP, 128); rm[0, 0, 1:L + 1] = 1.0
        left = 0 if first else min(OV, L)
        mo = torch.zeros(1, 1, NP, 128); mo[0, 0, 1:1 + left] = 1.0
        up = lambda t, dst, dt: ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dt, layout=TILE), dst)  # noqa: E731
        up(fm, self.fmask, FP32); up(g, self.gath, FP32); up(mk, self.mask, BF16); up(rm, self.rowm, FP32); up(mo, self.mo, FP32)
        self._last_key = key
        self._L = L

    def setup_window(self, mcache, row0, T_, first, prev_full, noise):
        """mcache rows row0..row0+T_-1 hold the frames' condition mixes; noise [128, L] host fp32."""
        self._set_shape(T_, first)
        L = self._L
        self.L = L
        if mcache.shape[1] == 1:                    # a ready window block [1,1,TPAD,4096] (fixed shape)
            m = ttnn.multiply(mcache, self.fmask)
        else:
            mr = ttnn.slice(mcache, [0, 0, row0, 0], [1, 32, row0 + TPAD, 128])      # [1,32,TPAD,128]
            mp = ttnn.permute(mr, (0, 2, 1, 3))
            if mr.buffer_address() != mcache.buffer_address():   # a full-range slice returns the buffer itself
                ttnn.deallocate(mr)
            m0 = ttnn.reshape(mp, (1, 1, TPAD, 4096))
            m = ttnn.multiply(m0, self.fmask)                                    # frames beyond the window: zero
            ttnn.deallocate(mp)
        A = ttnn.linear(m, self.wlc, dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ck4)  # [TPAD, 6144]
        ttnn.deallocate(m)
        a0 = ttnn.slice(A, [0, 0, 0, 0], [1, 1, TPAD, 2048])
        a1 = ttnn.slice(A, [0, 0, 0, 2048], [1, 1, TPAD, 4096])
        a2 = ttnn.slice(A, [0, 0, 0, 4096], [1, 1, TPAD, 6144])
        ttnn.deallocate(A)
        y = ttnn.add(ttnn.add(ttnn.matmul(self.smt, a0, compute_kernel_config=self.ck4), a1),
                     ttnn.matmul(self.spt, a2, compute_kernel_config=self.ck4))
        y = ttnn.add(y, self.blc)
        al = ttnn.matmul(self.gath, y, compute_kernel_config=self.ck4)            # fp32 [NP, 2048], rows 1..L
        ttnn.deallocate(y)
        if not first:
            keep = ttnn.multiply(al, self.mrest)
            shp = ttnn.matmul(self.Sh, self.align, dtype=FP32, compute_kernel_config=self.ck4)
            al2 = ttnn.add(keep, shp)
            ttnn.deallocate(keep); ttnn.deallocate(shp); ttnn.deallocate(al)
            al = al2
        alb = ttnn.typecast(al, BF16)
        ttnn.deallocate(al)
        ttnn.copy(alb, self.align)
        ttnn.deallocate(alb)
        cc = ttnn.linear(self.align, self.dit.wma, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck4)
        ttnn.copy(cc, self.Cc)
        ttnn.deallocate(cc)
        xn = torch.zeros(1, 1, NP, 128); xn[0, 0, 1:L + 1] = noise.T
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(xn, dtype=FP32, layout=TILE), self.x)
        npr = ttnn.multiply(self.x, self.mo)
        ttnn.copy(npr, self.npr)
        ttnn.deallocate(npr)
        if first:
            zl = ttnn.multiply(self.lpr, 0.0)
            ttnn.copy(zl, self.lpr)
            ttnn.deallocate(zl)
        else:
            lp = ttnn.matmul(self.Sh, prev_full, dtype=FP32, compute_kernel_config=self.ck4)
            lp2 = ttnn.multiply(lp, self.mo)
            ttnn.copy(lp2, self.lpr)
            ttnn.deallocate(lp); ttnn.deallocate(lp2)

    # ---------------------------------------------------------------- one Euler step (traced per step index)
    def step(self, s, steps=30, cfg=1.7):
        dit = self.dit
        t = s / steps
        if True:   # overlap blend: x = x (1 - mo) + mo (a_t noise_p + t lat_p); mo is zero on the first window
            a_t = 1.0 - (1.0 - 1e-6) * t
            blend = ttnn.add(ttnn.multiply(self.npr, a_t), ttnn.multiply(self.lpr, t))
            inv = ttnn.multiply(self.x, ttnn.rsub(self.mo, 1.0))
            nx = ttnn.add(inv, blend)
            ttnn.deallocate(blend); ttnn.deallocate(inv)
            ttnn.copy(nx, self.x)
            ttnn.deallocate(nx)
        xb = ttnn.typecast(self.x, BF16)
        xa = ttnn.concat([xb, self.onehot], dim=-1)                       # [1,1,NP,160]
        ttnn.deallocate(xb)
        tok = ttnn.linear(xa, dit.wx_aug[s], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ck4)
        ttnn.deallocate(xa)
        tc = ttnn.add(tok, self.Cc)
        h = ttnn.concat([tc, tok], dim=0)                                  # [2,1,NP,2048]: cond, uncond
        ttnn.deallocate(tc); ttnn.deallocate(tok)
        dit.mask = self.mask
        for w in dit.L:
            h = dit.block(h, w)
        d = ttnn.linear(h, dit.wq, dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ck4)
        ttnn.deallocate(h)
        dc = ttnn.slice(d, [0, 0, 0, 0], [1, 1, NP, 128])
        du = ttnn.slice(d, [1, 0, 0, 0], [2, 1, NP, 128])
        ttnn.deallocate(d)
        v = ttnn.add(ttnn.multiply(dc, cfg), ttnn.multiply(du, 1.0 - cfg))
        ttnn.deallocate(dc); ttnn.deallocate(du)
        vm = ttnn.multiply(v, self.rowm)
        ttnn.deallocate(v)
        nx = ttnn.add(self.x, ttnn.multiply(vm, 1.0 / steps))
        ttnn.deallocate(vm)
        if s == steps - 1:        # overlap rows = the previous latents at the end
            keep = ttnn.multiply(nx, ttnn.rsub(self.mo, 1.0))
            nx2 = ttnn.add(keep, self.lpr)
            ttnn.deallocate(keep); ttnn.deallocate(nx)
            nx = nx2
        ttnn.copy(nx, self.x)
        ttnn.deallocate(nx)

    def capture(self, steps=30):
        """30 step traces for full windows (SDPA with the logical 690 length) and, when that mode is on, 30 more with
        the mask tensor for the shorter last window."""
        ttnn.synchronize_device(self.dev)
        self.traces, self.traces_m = [], []
        modes = [(False, self.traces)] + ([(True, self.traces_m)] if D.SDPA_LOGICAL else [])
        for use_mask, lst in modes:
            self.dit.use_mask = use_mask
            for s in range(steps):
                tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
                self.step(s, steps)
                ttnn.end_trace_capture(self.dev, tid, cq_id=0)
                lst.append(tid)
        self.dit.use_mask = False
        ttnn.synchronize_device(self.dev)

    def warm_masked(self):
        self.dit.use_mask = True
        self.step(0); self.step(29)
        self.dit.use_mask = False

    def solve(self, steps=30, traced=True):
        short = getattr(self, "L", LFULL) < LFULL and D.SDPA_LOGICAL
        tr = self.traces_m if short else self.traces
        self.dit.use_mask = short
        for s in range(steps):
            if traced and tr:
                ttnn.execute_trace(self.dev, tr[s], cq_id=0, blocking=False)
            else:
                self.step(s, steps)
        self.dit.use_mask = False

    def latent_host(self):
        return ttnn.to_torch(self.x).float()[0, 0, 1:self.L + 1].T.contiguous()     # [128, L]


class Resampler:
    """44.1 -> 32 kHz, torchaudio's sinc_interp_hann kernel (width 6, rolloff 0.99) as two matmuls over 441-sample rows:
    out[n*320 + r] = sum_k kern[r, k] w_pad[n*441 + k], k < 459 = rows n (441) and the first 18 samples of row n+1."""

    def __init__(self, dev, orig=441, new=320, width=6, rolloff=0.99):
        self.dev = dev
        base = min(orig, new) * rolloff
        self.ww = math.ceil(width * orig / base)                               # 9
        idx = torch.arange(-self.ww, self.ww + orig, dtype=torch.float64)[None, None] / orig
        t = torch.arange(0, -new, -1, dtype=torch.float64)[:, None, None] / new + idx
        t *= base
        t = t.clamp_(-width, width)
        window = torch.cos(t * math.pi / width / 2) ** 2
        t *= math.pi
        kern = torch.where(t == 0, torch.tensor(1.0, dtype=torch.float64), t.sin() / t) * window * (base / orig)
        kern = kern.float()[:, 0]                                               # [320, 459]
        K = kern.shape[1]
        self.orig, self.new, self.K = orig, new, K
        k1 = torch.zeros(448, 320); k1[:orig] = kern[:, :orig].T
        k2 = torch.zeros(448, 320); k2[:K - orig] = kern[:, orig:].T
        self.k1 = cpu(k1[None, None], dev, FP32)
        self.k2 = cpu(k2[None, None], dev, FP32)
        self.ck = ckc(dev, ttnn.MathFidelity.HiFi4, True)
        self.RCH = 2048                                      # rows (441 samples) per fixed-shape chunk
        self.rb = ttnn.zeros([1, 1, self.RCH, 448], dtype=FP32, layout=TILE, device=dev, memory_config=DRAM)
        self.rnb = ttnn.zeros([1, 1, self.RCH, 448], dtype=FP32, layout=TILE, device=dev, memory_config=DRAM)

    def __call__(self, w44):
        """w44 [C, N] host fp32 -> [C, ceil(N*320/441)] host fp32 (computed on the card)."""
        C, N = w44.shape
        tl = int(math.ceil(self.new * N / self.orig))
        rows = (N + 2 * self.ww + self.orig + self.orig - 1) // self.orig + 1
        outs = []
        nch = -(-rows // self.RCH)
        for c in range(C):
            wp = torch.zeros((nch * self.RCH + 1) * self.orig)
            wp[self.ww:self.ww + N] = w44[c]
            Rall = torch.zeros(nch * self.RCH + 1, 448)
            Rall[:, :self.orig] = wp.reshape(-1, self.orig)
            pieces = []
            for j in range(nch):
                R = Rall[j * self.RCH:(j + 1) * self.RCH][None, None]
                Rn = Rall[j * self.RCH + 1:(j + 1) * self.RCH + 1][None, None]
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(R.contiguous(), dtype=FP32, layout=TILE), self.rb)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(Rn.contiguous(), dtype=FP32, layout=TILE), self.rnb)
                y = ttnn.add(ttnn.matmul(self.rb, self.k1, compute_kernel_config=self.ck),
                             ttnn.matmul(self.rnb, self.k2, compute_kernel_config=self.ck))
                pieces.append(ttnn.to_torch(y).float().reshape(-1))
                ttnn.deallocate(y)
            outs.append(torch.cat(pieces)[:tl])
        return torch.stack(outs)
