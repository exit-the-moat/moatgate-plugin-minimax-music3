# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Music3 DAV (DAC-style decoder, 64 -> 1536 -> 96 channels, x512 upsampling) on one p150a. Ep6, mm3.

Adapted from Exit the Moat Episode 0's Drama 3 codec decoder on the card (drama3/tt/codec_device.py, Apache-2.0),
modified for the non-causal DAC layout of MiniMax-Music3:
- conv k7, dilation d, symmetric padding 3d: ttnn.conv1d, L output rows;
- ConvTranspose1d(k=2s, stride s, padding s/2) as a k=3 conv to s*Cout channels (phase r uses taps
  x[m-1] W[r+p+s] (r < p), x[m] W[r+p], x[m+1] W[r+p-s] (r >= p)), then the row-major reshape [L, s*C] -> [L*s, C];
- Snake1d x + 1/(alpha+1e-9) sin(alpha x)^2 as one multiply with fused SIN, SQUARE + addcmul;
- k=1 convs as ttnn.linear. Activations fp32 between ops, conv inputs rounded to bf16, weights bf16.
Stereo: the 128 latent channels fold into 2 x 64 (left, right), decoded one after the other.
"""
from __future__ import annotations

import math

import torch
import ttnn

import mm3_tt as T
from mm3_tt import BF16, FP32, TILE, DRAM, ckc

ACT = FP32
import os
DWDT = {"bf16": BF16, "bfp8": ttnn.bfloat8_b}[os.environ.get("MM3_DAV_WDT", "bf16")]
SNAKE_KERNEL = os.environ.get("MM3_SNAKE_KERNEL", "1") == "1"
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")


def load_dav_modules():
    import mm3_model as M
    return M.build_dav()          # weight norms folded, fp32


class _Conv:
    def __init__(self, w, b, k, d, pad, dev):
        self.k, self.d, self.pad = k, d, pad
        self.cout, self.cin = w.shape[0], w.shape[1]
        if k == 1:
            self.w = ttnn.from_torch(w[:, :, 0].T.contiguous().float().to(torch.bfloat16), dtype=DWDT, layout=TILE, device=dev)
            self.b = ttnn.from_torch(b.reshape(1, -1).float().to(torch.bfloat16), dtype=BF16, layout=TILE, device=dev)
        else:
            self.w = ttnn.from_torch(w.float().contiguous().to(torch.bfloat16), dtype=BF16)
            self.b = ttnn.from_torch(b.float().reshape(1, 1, 1, -1).to(torch.bfloat16), dtype=BF16)
        self.layout = (ttnn.TensorMemoryLayout.BLOCK_SHARDED if max(self.cin, self.cout) >= 384
                       else ttnn.TensorMemoryLayout.HEIGHT_SHARDED)


class TTDAV:
    def __init__(self, dev, dav=None):
        dav = dav or load_dav_modules()
        self.dev = dev
        self.ck = ckc(dev, ttnn.MathFidelity.HiFi4, True)
        dp = dav.dec_in_proj
        self.inp = _Conv(dp.weight.detach(), dp.bias.detach(), 1, 1, 0, dev)
        m = dav.decoder.model
        st = [("conv", self._conv(m[0]))]
        for blk in list(m)[1:5]:
            sn, tr, *res = list(blk.block)
            st.append(("snake", self._snake(sn)))
            st.append(("trans", self._trans(tr)))
            for ru in res:
                s1, c7, s2, c1 = list(ru.block)
                st.append(("res", [self._snake(s1), self._conv(c7), self._snake(s2), self._conv(c1)]))
        st.append(("snake", self._snake(m[5])))
        st.append(("conv", self._conv(m[6], pad_out_to=32)))
        st.append(("tanh", None))
        self.stages = st

    def _conv(self, conv, pad_out_to=None):
        w, b = conv.weight.detach().float(), conv.bias.detach().float()
        cout, cin, k = w.shape
        if pad_out_to and cout < pad_out_to:
            w = torch.cat([w, torch.zeros(pad_out_to - cout, cin, k)])
            b = torch.cat([b, torch.zeros(pad_out_to - cout)])
        d = conv.dilation[0]
        return _Conv(w, b, k, d, (k - 1) * d // 2, self.dev)

    def _trans(self, tc):
        w, b = tc.weight.detach().float(), tc.bias.detach().float()       # [Cin, Cout, 2s]
        cin, cout, k = w.shape
        s = tc.stride[0]
        p = tc.padding[0]
        assert k == 2 * s and p == s // 2, (k, s, p)
        wc = torch.zeros(s * cout, cin, 3)
        for r in range(s):
            sl = slice(r * cout, (r + 1) * cout)
            wc[sl, :, 1] = w[:, :, r + p].T
            if r < p:
                wc[sl, :, 0] = w[:, :, r + p + s].T
            else:
                wc[sl, :, 2] = w[:, :, r + p - s].T
        return _Conv(wc, b.repeat(s), 3, 1, 1, self.dev), s, cout

    def _snake(self, sn):
        a = sn.alpha.detach().float().reshape(1, 1, -1)
        mk = lambda t: ttnn.from_torch(t, dtype=ACT, layout=TILE, device=self.dev)  # noqa: E731
        inv = (a + 1e-9).reciprocal()
        mk32 = lambda t: ttnn.from_torch(t.expand(1, 32, -1).contiguous(), dtype=FP32, layout=TILE, device=self.dev)  # noqa: E731
        return mk(a), mk(inv), mk32(a), mk32(inv)

    def _snake_kernel(self, x, a32, i32):
        """Episode 0's fused Snake1d (tt-kernels codec_snake): x [1, L, C] fp32 TILE -> snake(x) bf16 TILE, one pass.
        Padded rows (L not a multiple of 32) are computed too and ignored downstream."""
        L, C = x.shape[-2], x.shape[-1]
        key = (L, C)
        if not hasattr(self, "_sk"):
            self._sk = {}
        if key not in self._sk:
            R, CT = -(-L // 32), C // 32
            items = R * CT
            g = self.dev.compute_with_storage_grid_size()
            per = max(-(-items // (g.x * g.y)), min(8, items))
            nc = -(-items // per)
            cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            work = [(c, i * per, min(per, items - i * per)) for i, c in enumerate(cores)]
            ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
            dram = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 32, 32]), BF16, TILE, self.dev, DRAM)
            cts = ([R, CT] + ta(x) + ta(a32) + ta(i32), [R, CT] + ta(dram), [R])
            ttnn.deallocate(dram)
            ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in (0, 1, 2, 3):
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ccfg.unpack_to_dest_mode = modes
            cb = lambda i, dt, pg, n: ttnn.CBDescriptor(  # noqa: E731
                total_size=pg * n, core_ranges=crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=pg)])
            cbs = [cb(0, FP32, 4096, 4), cb(1, FP32, 4096, 2), cb(2, FP32, 4096, 2), cb(16, BF16, 2048, 4)]
            self._sk[key] = (crs, work, cts, ccfg, cbs)
        crs, work, cts, ccfg, cbs = self._sk[key]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, L, C]), BF16, TILE, self.dev, DRAM)
        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        xa, aa, ia, oa = x.buffer_address(), a32.buffer_address(), i32.buffer_address(), out.buffer_address()
        for c, i0, n in work:
            rrt[c.x][c.y] = [i0, n, xa, aa, ia]
            wrt[c.x][c.y] = [i0, n, oa]
            crt[c.x][c.y] = [i0, n]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
        kernels = [kd("snake_reader.cpp", cts[0], rrt, ttnn.ReaderConfigDescriptor()),
                   kd("snake_writer.cpp", cts[1], wrt, ttnn.WriterConfigDescriptor()),
                   kd("snake_compute.cpp", cts[2], crt, ccfg)]
        ttnn.generic_op([x, a32, i32, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def _snake_op(self, x, ai):
        if SNAKE_KERNEL and x.dtype == FP32:
            return self._snake_kernel(x, ai[2], ai[3])
        a, inv = ai[:2]
        t = ttnn.multiply(x, a, activations=[ttnn.UnaryOpType.SIN, ttnn.UnaryOpType.SQUARE])
        y = ttnn.addcmul(x, t, inv, value=1.0)
        ttnn.deallocate(t)
        return y

    def _conv_op(self, x, L, c):
        xb = ttnn.typecast(x, BF16) if x.dtype != BF16 else x
        if c.k == 1:
            y = ttnn.linear(xb, c.w, bias=c.b, compute_kernel_config=self.ck, dtype=ACT)
        else:
            cfg = ttnn.Conv1dConfig(weights_dtype=DWDT, shard_layout=c.layout, deallocate_activation=False)
            y, [c.w, c.b] = ttnn.conv1d(
                input_tensor=xb, weight_tensor=c.w, bias_tensor=c.b, device=self.dev, in_channels=c.cin,
                out_channels=c.cout, batch_size=1, input_length=L, kernel_size=c.k, stride=1, padding=c.pad,
                dilation=c.d, groups=1, dtype=ACT, conv_config=cfg, compute_config=self.ck,
                return_weights_and_bias=True)
            if y.is_sharded():
                y2 = ttnn.sharded_to_interleaved(y, DRAM)
                ttnn.deallocate(y)
                y = y2
            n = 1
            for dsz in list(y.shape)[:-1]:
                n *= dsz
            y = ttnn.reshape(y, (1, n, y.shape[-1]))
            if n != L:
                y = ttnn.slice(y, [0, 0, 0], [1, L, y.shape[-1]])
            if y.layout != TILE:
                y = ttnn.to_layout(y, TILE)
        if xb is not x:
            ttnn.deallocate(xb)
        return y

    def decode_channel(self, z, keep=None):
        """z [1, L, 64] fp32 card -> audio [L*512] host fp32 (keep=(a, b): only samples a..b-1 leave the card)."""
        L = z.shape[1]
        x = self._conv_op(z, L, self.inp)
        for kind, p in self.stages:
            if kind == "conv":
                y = self._conv_op(x, L, p)
            elif kind == "snake":
                y = self._snake_op(x, p)
            elif kind == "trans":
                c, s, cout = p
                t = self._conv_op(x, L, c)
                t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
                t = ttnn.reshape(t, (1, L * s, cout))
                L = L * s
                y = ttnn.to_layout(t, TILE)
                ttnn.deallocate(t)
            elif kind == "res":
                s1, c7, s2, c1 = p
                a = self._snake_op(x, s1)
                b = self._conv_op(a, L, c7); ttnn.deallocate(a)
                a = self._snake_op(b, s2); ttnn.deallocate(b)
                b = self._conv_op(a, L, c1); ttnn.deallocate(a)
                y = ttnn.add(x, b); ttnn.deallocate(b)
            elif kind == "tanh":
                y = ttnn.clamp(ttnn.tanh(x), -1.0, 1.0)
            ttnn.deallocate(x)
            x = y
        xt = ttnn.transpose(x, -2, -1)                                   # [1, 32, L]: row 0 = the real channel
        ttnn.deallocate(x)
        a, b = keep if keep is not None else (0, L)
        ch = ttnn.slice(xt, [0, 0, a], [1, 1, b])
        ttnn.deallocate(xt)
        out = ttnn.to_torch(ch).float().reshape(-1)[: b - a]
        ttnn.deallocate(ch)
        return out

    def __call__(self, latent):
        """latent [128, L] host fp32 -> wave [2, L*512] host fp32."""
        L = latent.shape[1]
        outs = []
        for ch in range(2):
            z = latent[ch * 64:(ch + 1) * 64].T.contiguous()[None]      # [1, L, 64]
            zt = ttnn.from_torch(z, dtype=ACT, layout=TILE, device=self.dev)
            outs.append(self.decode_channel(zt))
        return torch.stack(outs)


    def decode_dev(self, xlat, L, keep):
        """xlat [1,1,NP,128] fp32 card latents at token rows 1..L -> stereo [2, kept samples] host."""
        outs = []
        for ch in range(2):
            z = ttnn.slice(xlat, [0, 0, 1, ch * 64], [1, 1, L + 1, (ch + 1) * 64])
            z = ttnn.reshape(z, (1, L, 64))
            outs.append(self.decode_channel(z, keep))
        return torch.stack(outs)


class FixedDAV:
    """The DAV at one fixed shape (L0 = 689 latents per window): traced for full windows; a shorter last window runs
    the same programs eagerly with its samples beyond the true length zeroed after every conv (= the reference's
    zero padding at the window end), so nothing compiles at run time."""

    def __init__(self, tdav: TTDAV, xlat, L0=689):
        self.d, self.dev, self.L0, self.xlat = tdav, tdav.dev, L0, xlat
        lens, L = [L0], L0
        for kind, p in tdav.stages:
            if kind == "trans":
                L *= p[1]
                lens.append(L)
        self.lens = lens
        self.masks = {n: ttnn.ones([1, n, 1], dtype=ACT, layout=TILE, device=self.dev, memory_config=DRAM) for n in lens}
        self.valid = L0
        self.trace = None
        self.out = None

    def set_valid(self, L):
        if L == self.valid:
            return
        Ls, k = L, 0
        for n in self.lens:
            m = torch.zeros(1, n, 1); m[0, :Ls] = 1.0
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(m, dtype=ACT, layout=TILE), self.masks[n])
            if k < 4:
                Ls *= (8, 8, 4, 2)[k]
            k += 1
        self.valid = L

    def _mask(self, x, n, use):
        if not use:
            return x
        y = ttnn.multiply(x, self.masks[n])
        ttnn.deallocate(x)
        return y

    def _channel(self, ch, use_mask):
        d, L = self.d, self.L0
        z = ttnn.slice(self.xlat, [0, 0, 1, ch * 64], [1, 1, L + 1, (ch + 1) * 64])
        z = ttnn.reshape(z, (1, L, 64))
        x = self._mask(d._conv_op(z, L, d.inp), L, use_mask)
        for kind, p in d.stages:
            if kind == "conv":
                y = d._conv_op(x, L, p)
                if p.cout != 32:
                    y = self._mask(y, L, use_mask)
            elif kind == "snake":
                y = d._snake_op(x, p)
            elif kind == "trans":
                c, s, cout = p
                t = d._conv_op(x, L, c)
                t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
                t = ttnn.reshape(t, (1, L * s, cout))
                L = L * s
                y = self._mask(ttnn.to_layout(t, TILE), L, use_mask)
                ttnn.deallocate(t)
            elif kind == "res":
                s1, c7, s2, c1 = p
                a = d._snake_op(x, s1)
                b = self._mask(d._conv_op(a, L, c7), L, use_mask); ttnn.deallocate(a)
                a = d._snake_op(b, s2); ttnn.deallocate(b)
                b = self._mask(d._conv_op(a, L, c1), L, use_mask); ttnn.deallocate(a)
                y = ttnn.add(x, b); ttnn.deallocate(b)
            elif kind == "tanh":
                y = ttnn.clamp(ttnn.tanh(x), -1.0, 1.0)
            ttnn.deallocate(x)
            x = y
        xt = ttnn.transpose(x, -2, -1)
        ttnn.deallocate(x)
        ch0 = ttnn.slice(xt, [0, 0, 0], [1, 1, L])
        ttnn.deallocate(xt)
        rm = ttnn.to_layout(ch0, ttnn.ROW_MAJOR_LAYOUT)        # 1 row: the PCIe read is L samples, not 32 L
        ttnn.deallocate(ch0)
        return rm

    def _both(self, use_mask):
        return [self._channel(0, use_mask), self._channel(1, use_mask)]

    def warm(self):
        for o in self._both(False) + self._both(True):
            ttnn.deallocate(o)

    def capture(self):
        ttnn.synchronize_device(self.dev)
        self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.out = self._both(False)
        ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)
        self.trace_m = ttnn.begin_trace_capture(self.dev, cq_id=0)       # the masked variant (shorter last window)
        self.out_m = self._both(True)
        ttnn.end_trace_capture(self.dev, self.trace_m, cq_id=0)

    def __call__(self, L, keep):
        """latents in xlat rows 1..L -> stereo [2, kept samples] host."""
        a, b = keep
        if L == self.L0 and self.trace is not None:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=False)
            w = torch.stack([ttnn.to_torch(o).float().reshape(-1) for o in self.out])
        elif self.trace is not None:
            self.set_valid(L)
            ttnn.execute_trace(self.dev, self.trace_m, cq_id=0, blocking=False)
            w = torch.stack([ttnn.to_torch(o).float().reshape(-1) for o in self.out_m])
        else:
            self.set_valid(L)
            o = self._both(True)
            w = torch.stack([ttnn.to_torch(t).float().reshape(-1) for t in o])
            for t in o:
                ttnn.deallocate(t)
        return w[:, a:b]
