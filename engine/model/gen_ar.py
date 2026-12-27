# mm3 M1: AR stage on the card (host glue), compared with the CPU reference dumps.
#   python gen_ar.py <refdir> <outdir> forced|free [max_frames]
import json, sys, time
from pathlib import Path

import torch
import ttnn

import mm3_model as M          # CPU reference helpers (sampler, prompt)
import mm3_ar as A

ref, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
spec = json.load(open(ref / "spec.json"))
ids = json.load(open(ref / "prompt_ids.json"))
R = torch.load(ref / "ar_dump.pt")
max_frames = int(sys.argv[4]) if len(sys.argv) > 4 else int(spec["max_frames"])
sseed = M.derive_sampling_seed("minimax-ttm-ar", int(spec["seed"]))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=0)
t0 = time.time()
P = len(ids["cond"])
bb = A.TTBackbone(dev, max_seq=((P + max_frames + 64) // 128 + 1) * 128, log=log)
dp = A.TTDepth(dev)
log(f"weights on card {time.time() - t0:.0f}s")

emb = bb.embed
rows = torch.tensor([ids["cond"], ids["uncond"]])
tp = time.time()
for p in range(P):
    h, lg = bb.step(emb[rows[:, p]].float(), p)
    if p < P - 1:
        ttnn.deallocate(h); ttnn.deallocate(lg)
log(f"prefill (as {P} decode steps) {time.time() - tp:.1f}s")

stats = []
FH, CODES = [], []
position = 0
pos_tok = P
f = 0
t_ar = time.time()
while True:
    H = ttnn.to_torch(h).float().reshape(-1, 4096)[:2]
    L = ttnn.to_torch(lg).float().reshape(-1, A.C0W)[:2, :16385]
    ttnn.deallocate(h); ttnn.deallocate(lg)
    st = {"f": f}
    if f < R["hidden"].shape[0]:
        st["hid"] = pcc(H, R["hidden"][f]); st["c0lg"] = pcc(L, R["c0_logits"][f])
    guided = M.c0_guided(L[0:1], L[1:2])[0]
    if f < R["c0_guided"].shape[0]:
        gr = R["c0_guided"][f]
        fin = torch.isfinite(gr) & torch.isfinite(guided)
        st["c0err"] = (guided[fin] - gr[fin]).abs().max().item() if fin.any() else None
    s = M.sample_seeded(guided, sseed, position)
    rc = R["codes"][f] if f < R["codes"].shape[0] else None
    if mode == "forced":
        s = 0 if rc[0] < 0 else int(rc[0]) + 1
    st["c0"] = s - 1
    if s == 0:
        stats.append(st)
        log(f"stop at frame {f}")
        break
    c0 = s - 1
    c0e = emb[c0 + A.AUDIO_CODE_OFFSET].float()
    raw = torch.zeros(2, 1, 32, 4096)
    raw[:, 0, 0] = H
    raw[:, 0, 1] = c0e
    codes, outs = [c0], []
    for i in range(1, 8):
        seq = dp.project(A.to_dev(raw.to(torch.bfloat16), dev))
        o, lgd = dp.run(seq, i)
        ttnn.deallocate(seq)
        g = lgd[1] + (lgd[0] - lgd[1]) * M.CFG_AR
        c = M.sample_seeded(g, sseed, position + i)
        if mode == "forced":
            c = int(rc[i])
        if rc is not None and R["depth_out"] is not None and f < R["depth_out"].shape[0]:
            st[f"d{i}"] = pcc(o, R["depth_out"][f][i - 1])
            st[f"e{i}"] = (g - R["depth_guided"][f][i - 1]).abs().max().item()
        outs.append(o); codes.append(c)
        if i < 7:
            raw[:, 0, i + 1] = dp.extra[c + (i - 1) * 1024].float()
    position += 8
    st["codes"] = codes
    st["match"] = (rc is not None) and codes == [int(v) for v in rc]
    stats.append(st)
    CODES.append(codes)
    if f > 0:
        FH.append(torch.cat([H[0]] + [o[0] for o in outs]))
    if len(FH) >= max_frames:
        break
    fb = (c0e + sum(dp.extra[codes[k] + (k - 1) * 1024].float() for k in range(1, 8))) * (8 ** -0.5)
    h, lg = bb.step(fb[None].expand(2, -1).contiguous(), pos_tok)
    pos_tok += 1
    f += 1
    if f % 25 == 0:
        el = time.time() - t_ar
        nm = sum(1 for x in stats if x.get("match"))
        log(f"frame {f} {el / f * 1000:.0f} ms/frame  hid {st.get('hid', 0):.5f} c0lg {st.get('c0lg', 0):.5f} "
            f"d7 {st.get('d7', 0):.5f} matches {nm}/{len(stats)}")
T = len(FH)
el = time.time() - t_ar
log(f"AR done frames={T} {el:.1f}s ({el / max(1, f) * 1000:.0f} ms/frame, host glue incl.)")
torch.save(torch.stack(FH), out / "frame_hidden.pt")
json.dump({"mode": mode, "frames": T, "stats": stats, "ar_s": el}, open(out / "ar_card.json", "w"))
# first divergence in free mode
first_mis = next((x["f"] for x in stats if not x.get("match", False)), None)
mins = {k: min(x[k] for x in stats if k in x) for k in ["hid", "c0lg", "d1", "d7"] if any(k in x for x in stats)}
import numpy as np
c0e_ = [x["c0err"] for x in stats if x.get("c0err") is not None]
de_ = [x[f"e{i}"] for x in stats for i in range(1, 8) if f"e{i}" in x]
log(f"GUIDED_ERR c0 median {np.median(c0e_):.4f} p99 {np.percentile(c0e_, 99):.4f}  depth median {np.median(de_):.4f} p99 {np.percentile(de_, 99):.4f}")
log(f"SUMMARY mode={mode} frames={T} first_code_mismatch={first_mis} min_pcc={mins}")
ttnn.close_mesh_device(dev)
print("GEN_AR_DONE")
