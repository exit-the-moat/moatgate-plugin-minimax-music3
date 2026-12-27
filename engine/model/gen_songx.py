# mm3: lyrics + caption -> song with every stage on the card (p150a device 0), traced AR + traced DiT steps.
#   python gen_songx.py <songs.json> <outdir> [--only name,name] [--repeat N]
# songs.json: [{"name", "caption", "lyrics", "seed", "max_frames"}, ...]. All weights, tables and buffers are
# allocated and every program compiled before the first trace capture; nothing persistent is allocated after it.
import argparse, json, os, subprocess, time
from pathlib import Path

import soundfile as sf
import torch
import ttnn

import mm3_model as M
import mm3_tt as T
import mm3_arx as X
import mm3_dit as D
import mm3_dav as V
import mm3_ditx as A

ap = argparse.ArgumentParser()
ap.add_argument("songs")
ap.add_argument("out")
ap.add_argument("--only", default="")
ap.add_argument("--repeat", type=int, default=1)
ap.add_argument("--max-frames", type=int, default=7550)
ap.add_argument("--probe-dav", action="store_true")
ap.add_argument("--queue", default="", help="shared claim dir (production batch, mm4): several workers render one song list, "
                "each song once (claim = mkdir <queue>/claims/<name>)")
a = ap.parse_args()
songs = json.load(open(a.songs))
for s_ in songs:            # production lists may give a length in seconds instead of max_frames (25 frames per second)
    if "max_frames" not in s_:
        s_["max_frames"] = min(a.max_frames, int(round(25 * float(s_.get("length_s", 180)))))
if a.only:
    keep = set(a.only.split(","))
    songs = [s for s in songs if s["name"] in keep]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


NFMAX = a.max_frames + 64
MAXS = ((NFMAX + 512 + 127) // 128) * 128          # prompt <= 512 tokens assumed
t_open = time.time()
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1 << 16, trace_region_size=768 << 20)
tl = {}
t0 = time.time()
st = D.load_dit_state()
cw = torch.softmax(st["cond_layer_logits"].float(), 0)
ar = X.MusicAR(dev, max_seq=MAXS, nframes_max=NFMAX, cond_w=cw, log=log)
tl["ar_load_s"] = time.time() - t0
t1 = time.time()
dit = D.TTDiT(dev, st=st, log=log)
dav = V.TTDAV(dev)
ac = A.Acoustic(dev, dit, dav, log=log)
fdav = V.FixedDAV(dav, ac.x)
rs = A.Resampler(dev)
tl["acoustic_load_s"] = time.time() - t1
log(f"loaded: AR {tl['ar_load_s']:.0f}s, acoustic {tl['acoustic_load_s']:.0f}s")

# ---------------------------------------------------------------- warm-up (compile everything), then capture
t2 = time.time()
ar.set_counters(0, 0)
ar.pre_step()
ar.frame()
ttnn.synchronize_device(dev)
ar.warm_prefill()
prev = ttnn.zeros([1, 1, A.NP, 128], dtype=T.FP32, layout=T.TILE, device=dev)   # persistent: previous window's latents
noise0 = torch.zeros(128, A.LFULL)
wb = ar.window_block(0, 0, 200)
ac.setup_window(wb, 0, 200, True, None, noise0)
ac.step(0); ac.step(29)
ac.setup_window(wb, 0, 200, False, prev, noise0)
ttnn.deallocate(wb)
ac.step(0); ac.step(29)
cp = ttnn.clone(ac.x); ttnn.copy(cp, prev); ttnn.deallocate(cp)     # the per-window prev copy, compiled before the capture
ac.warm_masked()
fdav.warm()
if a.probe_dav:
    def _addrs():
        r = []
        for kind, p in dav.stages:
            if kind == "conv":
                r.append(p.w.buffer_address())
            elif kind == "res":
                r += [p[1].w.buffer_address(), p[3].w.buffer_address()]
            elif kind == "trans":
                r.append(p[0].w.buffer_address())
        return r
    addr = _addrs()
    dav.decode_dev(ac.x, 500, (0, 64))
    addr2 = _addrs()
    log("DAV conv weights stable across L:", addr == addr2)
rs(torch.zeros(2, 50000))
ttnn.synchronize_device(dev)
tl["compile_s"] = time.time() - t2
t3 = time.time()
ar.capture()
ac.capture()
fdav.capture()
tl["capture_s"] = time.time() - t3
log(f"compile {tl['compile_s']:.0f}s, capture {tl['capture_s']:.0f}s")
tl["t_open_epoch"], tl["t_ready_epoch"] = t_open, time.time()

MEMSTATS = os.environ.get("MM3_MEMSTATS") == "1"
mem_rows = []


def memstat(tag):
    """Allocator state of DRAM and L1 (all temporaries freed): the gate is equal numbers after capture and after
    every song, i.e. nothing persistent is allocated after the capture."""
    if not MEMSTATS:
        return
    ttnn.synchronize_device(dev)
    r = {"tag": tag}
    for bt in (ttnn.BufferType.DRAM, ttnn.BufferType.L1):
        v = ttnn.get_memory_view(dev, bt)
        f = {k: getattr(v, k) for k in dir(v) if not k.startswith("_") and isinstance(getattr(v, k), (int, float))}
        r[str(bt).split(".")[-1]] = f
    mem_rows.append(r)
    log("MEMSTAT", json.dumps(r))


memstat("after_capture")
commit = subprocess.run(["git", "-C", "/w", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
results = []
for rep in range(a.repeat):
    for spec in songs:
        name, seed = spec["name"], int(spec["seed"])
        if a.queue:
            try:
                os.makedirs(Path(a.queue) / "claims" / name)
            except FileExistsError:
                continue
            open(Path(a.queue) / "claims" / name / "owner", "w").write(f"gen_songx dev {os.environ.get('TT_VISIBLE_DEVICES')} {time.time():.3f}")
        maxf = int(spec["max_frames"])
        tm = {"name": name, "rep": rep}
        ts = time.time()
        prompt = M.build_prompt(spec["caption"], spec["lyrics"])
        ids = M.tokenize(prompt)
        uids = M.uncond_ids(ids)
        sseed = M.derive_sampling_seed("minimax-ttm-ar", seed)
        V_ = os.environ.get("MM3_VERBOSE") == "1"
        F, P, tma = ar.generate(ids, uids, sseed, maxf, verbose=V_)
        if rep == 0 and spec is songs[0]:
            memstat("song1_after_ar")
        if V_:
            log(f"  AR done F={F} P={P} {tma}")
        tm.update({"prompt_tokens": P, **tma})
        # acoustic
        tw = time.time()
        waves = []
        tdit = tdav = tset = 0.0
        windows = M.chunk_windows(F)
        for (ci, s0, e0, first, last) in windows:
            Tn = e0 - s0
            L = A.mel_len(Tn)
            g = torch.Generator().manual_seed(M.derive_seed(seed, "dit", ci))
            noise = torch.randn((1, 128, L), generator=g)[0]
            t_ = time.time()
            if V_:
                log(f"  window {ci} [{s0},{e0}) T={Tn} L={L} first={first} last={last}: setup")
            wb = ar.window_block(P, s0, Tn)
            ac.setup_window(wb, 0, Tn, first, prev, noise)
            ttnn.deallocate(wb)
            if rep == 0 and spec is songs[0] and ci < 2:
                memstat(f"song1_w{ci}_after_setup")
            if V_:
                ttnn.synchronize_device(dev); log("   solve")
            tset += time.time() - t_
            t_ = time.time()
            ac.solve()
            ttnn.synchronize_device(dev)
            tdit += time.time() - t_
            t_ = time.time()
            if V_:
                log("   dav")
            lt, rt = M.crop_bounds(first, last)
            Lout = L * 512
            waves.append(fdav(L, (lt, Lout - rt)))
            if rep == 0 and spec is songs[0] and (ci < 2 or last):
                memstat(f"song1_w{ci}_after_dav")
            tdav += time.time() - t_
            if not last:
                cp = ttnn.clone(ac.x)
                ttnn.copy(cp, prev)
                ttnn.deallocate(cp)
        w44 = torch.cat(waves, 1)
        t_ = time.time()
        w32 = rs(w44)
        if rep == 0 and spec is songs[0]:
            memstat("song1_after_resample")
        tm["resample_s"] = time.time() - t_
        tm.update({"windows": len(windows), "window_setup_s": tset, "dit_s": tdit, "dav_s": tdav,
                   "acoustic_s": time.time() - tw, "wall_s": time.time() - ts,
                   "audio_s": w32.shape[-1] / 32000})
        tm["rtf"] = tm["wall_s"] / tm["audio_s"]
        tm["t_start_epoch"], tm["t_end_epoch"] = ts, time.time()
        tm["dit_ms_per_step"] = tdit / max(1, len(windows)) / 30 * 1000
        tm["dav_ms_per_window"] = tdav / max(1, len(windows)) * 1000
        fn = f"{name}_r{rep}" if a.repeat > 1 else name
        sf.write(out / f"{fn}.wav", w32.T.numpy(), 32000)
        meta = dict(spec, settings={"dit_steps": 30, "dit_cfg": 1.7, "ar_cfg": 1.5, "top_k": 50,
                                    "weights": os.environ.get("MM3_WDT", "bfp8"), "pipeline": "gen_songx (all stages on card)"},
                    timing=tm, load=tl, commit=commit, device=f"p150a device {os.environ.get('TT_VISIBLE_DEVICES', '0')}")
        json.dump(meta, open(out / f"{fn}.json", "w"), indent=1)
        results.append(tm)
        memstat(f"after_song_{name}")
        log(f"SONG {fn}: {tm['audio_s']:.1f}s audio, wall {tm['wall_s']:.1f}s (RTF {tm['rtf']:.2f}); AR {tm['ar_s']:.1f}s "
            f"({tm['ms_per_frame']:.1f} ms/frame, {tm['frames']} frames, stop={tm['stop']}), prefill {tm['prefill_s']:.2f}s, "
            f"DiT {tdit:.1f}s ({tm['dit_ms_per_step']:.1f} ms/step), DAV {tdav:.1f}s, setup {tset:.1f}s, resample {tm['resample_s']:.2f}s")
tname = f"timing_dev{os.environ.get('TT_VISIBLE_DEVICES', '0')}.json" if a.queue else "timing.json"
json.dump({"load": tl, "runs": results, "memstats": mem_rows}, open(out / tname, "w"), indent=1)
ttnn.close_mesh_device(dev)
print("GEN_SONGX_DONE")
