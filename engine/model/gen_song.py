# mm3 M1: lyrics + caption -> song, every heavy stage on the card (p150a device 0).
#   python gen_song.py <spec.json> <outdir> [--hidden <frame_hidden.pt>]   (--hidden: skip the AR, use given frames)
# Host (temporary, M1): tokenizer, per-frame sampler/CFG glue + embedding lookups, the 8-layer condition mix +
# conv k3, crop/concat, 44.1 -> 32 kHz resample.
import argparse, json, subprocess, time
from pathlib import Path

import soundfile as sf
import torch
import ttnn

import mm3_model as M
import mm3_ar as A
import mm3_dit as D
import mm3_dav as V

ap = argparse.ArgumentParser()
ap.add_argument("spec")
ap.add_argument("out")
ap.add_argument("--hidden", default=None)
a = ap.parse_args()
spec = json.load(open(a.spec))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
seed, max_frames = int(spec["seed"]), int(spec["max_frames"])
tm = {}


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1 << 16, trace_region_size=0)
t0 = time.time()
if a.hidden is None:
    prompt = M.build_prompt(spec["caption"], spec["lyrics"])
    ids = M.tokenize(prompt)
    uids = M.uncond_ids(ids)
    P = len(ids)
    bb = A.TTBackbone(dev, max_seq=((P + max_frames + 64) // 128 + 1) * 128, log=log)
    dp = A.TTDepth(dev)
    tm["load_ar_s"] = time.time() - t0
    log(f"AR weights {tm['load_ar_s']:.0f}s, prompt {P} tokens")
    sseed = M.derive_sampling_seed("minimax-ttm-ar", seed)
    emb = bb.embed
    rows = torch.tensor([ids, uids])
    tp = time.time()
    for p in range(P):
        h, lg = bb.step(emb[rows[:, p]].float(), p)
        if p < P - 1:
            ttnn.deallocate(h); ttnn.deallocate(lg)
    tm["prefill_s"] = time.time() - tp
    FH, CODES, position, pos_tok, f, finish = [], [], 0, P, 0, "length"
    ta = time.time()
    while True:
        H = ttnn.to_torch(h).float().reshape(-1, 4096)[:2]
        L = ttnn.to_torch(lg).float().reshape(-1, A.C0W)[:2, :16385]
        ttnn.deallocate(h); ttnn.deallocate(lg)
        s = M.sample_seeded(M.c0_guided(L[0:1], L[1:2])[0], sseed, position)
        if s == 0:
            finish = "stop"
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
            c = M.sample_seeded(lgd[1] + (lgd[0] - lgd[1]) * M.CFG_AR, sseed, position + i)
            outs.append(o); codes.append(c)
            if i < 7:
                raw[:, 0, i + 1] = dp.extra[c + (i - 1) * 1024].float()
        position += 8
        CODES.append(codes)
        if f > 0:
            FH.append(torch.cat([H[0]] + [o[0] for o in outs]))
        if len(FH) >= max_frames:
            break
        fb = (c0e + sum(dp.extra[codes[k] + (k - 1) * 1024].float() for k in range(1, 8))) * (8 ** -0.5)
        h, lg = bb.step(fb[None].expand(2, -1).contiguous(), pos_tok)
        pos_tok += 1
        f += 1
        if f % 100 == 0:
            log(f"frame {f} {(time.time() - ta) / f * 1000:.0f} ms/frame")
    tm["ar_s"] = time.time() - ta
    tm["frames"] = len(FH)
    tm["finish"] = finish
    FH = torch.stack(FH)
    torch.save(FH, out / "frame_hidden.pt")
    torch.save(torch.tensor(CODES), out / "codes.pt")
    log(f"AR {len(FH)} frames ({finish}) {tm['ar_s']:.1f}s = {tm['ar_s'] / max(1, f) * 1000:.0f} ms/frame")
    for lay in bb.layers:                       # free the AR weights before the acoustic stage
        for k in ("wqkv", "wo", "wg", "wu", "wd", "kc", "vc"):
            ttnn.deallocate(getattr(lay, k))
    ttnn.deallocate(bb.lm)
    for lay in dp.layers:
        for k in ("wqkv", "wo", "wg", "wu", "wd"):
            ttnn.deallocate(getattr(lay, k))
    for hd in dp.heads:
        ttnn.deallocate(hd)
    del bb, dp
else:
    FH = torch.load(a.hidden).float()
    tm["frames"] = FH.shape[0]

t1 = time.time()
dit = D.TTDiT(dev, log=log)
dav = V.TTDAV(dev)
tm["load_acoustic_s"] = time.time() - t1
Tn = FH.shape[0]
waves, last_lat, last_cond = [], None, None
tdit = tdav = 0.0
for (ci, s0, e0, first, last) in M.chunk_windows(Tn):
    align = dit.condition_host(FH[s0:e0])
    g = torch.Generator().manual_seed(M.derive_seed(seed, "dit", ci))
    noise = torch.randn((1, 128, align.shape[1]), generator=g)[0]
    tw = time.time()
    lat, align_used = dit.solve(align, noise, last_lat, last_cond)
    tdit += time.time() - tw
    tw = time.time()
    wave = dav(lat).clamp(-1, 1)
    tdav += time.time() - tw
    ov = M.WIN_MEL // 2
    st_ = max(0, lat.shape[-1] - 2 * ov)
    en_ = max(st_, lat.shape[-1] - ov)
    last_lat, last_cond = lat[:, st_:en_].clone(), align_used[:, st_:en_].clone()
    lt, rt = M.crop_bounds(first, last)
    waves.append(wave[:, lt:wave.shape[-1] - rt if rt else wave.shape[-1]])
    log(f"window {ci} [{s0},{e0}) dit {tdit:.1f}s dav {tdav:.1f}s (cumulative)")
tm["dit_s"], tm["dav_s"] = tdit, tdav
w44 = torch.cat(waves, 1)
w32 = M.resample(w44)
name = spec.get("name", out.name)
sf.write(out / f"{name}.wav", w32.T.numpy(), 32000)
tm["audio_s"] = w32.shape[-1] / 32000
try:
    commit = subprocess.run(["git", "-C", "/w/model", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
except Exception:
    commit = ""
meta = dict(spec, settings={"dit_steps": 30, "dit_cfg": 1.7, "ar_cfg": 1.5, "top_k": 50, "dtype": "bf16 weights, card",
                            "ar": "card" if a.hidden is None else f"frames from {a.hidden}"},
            timing=tm, commit=commit, device="p150a device 0")
json.dump(meta, open(out / f"{name}.json", "w"), indent=1)
log(f"SONG {out / (name + '.wav')} {tm['audio_s']:.2f}s audio; timing {tm}")
ttnn.close_mesh_device(dev)
print("GEN_SONG_DONE")
