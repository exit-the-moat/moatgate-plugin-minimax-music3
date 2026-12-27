# mm3 stage pipeline, stage 2 (device 3): windows' condition mixes from <pipe>/<song>/ -> DiT -> DAV -> 32 kHz song.
# Window k's DiT + DAV run while device 0 generates the frames of window k+1.
import argparse, json, os, subprocess, time
from pathlib import Path
import soundfile as sf
import torch, ttnn
import mm3_model as M
import mm3_tt as T
import mm3_dit as D
import mm3_dav as V
import mm3_ditx as A

ap = argparse.ArgumentParser()
ap.add_argument("songs"); ap.add_argument("pipe"); ap.add_argument("out")
ap.add_argument("--only", default="")
ap.add_argument("--follow", action="store_true", help="render the songs in the order pipe_ar.py --queue lists them in <pipe>/seq/")
a = ap.parse_args()
songs = json.load(open(a.songs))
for s_ in songs:            # production lists may give length_s instead of max_frames (25 frames per second)
    if "max_frames" not in s_:
        s_["max_frames"] = min(7550, int(round(25 * float(s_.get("length_s", 180)))))
if a.only:
    keep = set(a.only.split(",")); songs = [s for s in songs if s["name"] in keep]
pipe, out = Path(a.pipe), Path(a.out); out.mkdir(parents=True, exist_ok=True)
log = lambda *x: print(time.strftime("%H:%M:%S"), "[AC]", *x, flush=True)  # noqa: E731
T_LAUNCH = time.time()
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1 << 16, trace_region_size=512 << 20)
t0 = time.time()
dit = D.TTDiT(dev, log=log)
dav = V.TTDAV(dev)
ac = A.Acoustic(dev, dit, dav, log=log)
fdav = V.FixedDAV(dav, ac.x)
rs = A.Resampler(dev)
wbuf = ttnn.zeros([1, 1, A.TPAD, 4096], dtype=T.BF16, layout=T.TILE, device=dev, memory_config=T.DRAM)
prev = ttnn.zeros([1, 1, A.NP, 128], dtype=T.FP32, layout=T.TILE, device=dev)
noise0 = torch.zeros(128, A.LFULL)
ac.setup_window(wbuf, 0, 200, True, None, noise0); ac.step(0); ac.step(29)
ac.setup_window(wbuf, 0, 200, False, prev, noise0); ac.step(0); ac.step(29)
cp = ttnn.clone(ac.x); ttnn.copy(cp, prev); ttnn.deallocate(cp)     # the per-window prev copy, compiled before the capture
ac.warm_masked()
fdav.warm(); rs(torch.zeros(2, 50000)); ttnn.synchronize_device(dev)
ac.capture(); fdav.capture()
log(f"ready {time.time() - t0:.0f}s")
mem_rows = []


def memstat(tag):
    ttnn.synchronize_device(dev)
    r = {"tag": tag}
    for bt in (ttnn.BufferType.DRAM, ttnn.BufferType.L1):
        v = ttnn.get_memory_view(dev, bt)
        r[str(bt).split(".")[-1]] = v.total_bytes_allocated_per_bank
    mem_rows.append(r)
    log("MEMSTAT", json.dumps(r))


memstat("after_capture")
commit = subprocess.run(["git", "-C", "/w", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def wait(p, t_min=None):
    while True:
        if p.exists():
            try:
                o = torch.load(p)
                if t_min is None or o.get("t", t_min) >= t_min:
                    return o
            except Exception:
                pass
        time.sleep(0.005)


def follow():
    """the songs in pipe_ar's claim order (<pipe>/seq/NNNN.json), until ALL_AR_DONE says there are no more"""
    by = {s["name"]: s for s in songs}
    k = 0
    while True:
        f = pipe / "seq" / f"{k:04d}.json"
        if f.exists():
            yield by[json.load(open(f))["name"]]
            k += 1
            continue
        if (pipe / "ALL_AR_DONE.pt").exists():
            try:
                n = torch.load(pipe / "ALL_AR_DONE.pt").get("n", 0)
            except Exception:
                n = None
            if n is not None and k >= n:
                return
        time.sleep(0.05)


results = []
for spec in (follow() if a.follow else songs):
    d = pipe / spec["name"]
    st = wait(d / "start.pt", T_LAUNCH - 300)
    seed = int(spec["seed"])
    waves, ci, tdit, tdav, waitt, t_first = [], 0, 0.0, 0.0, 0.0, None
    while True:
        tw = time.time()
        w = wait(d / f"w{ci:03d}.pt", st["t"])
        waitt += time.time() - tw
        Tn, first, last = w["T"], w["first"], w["last"]
        L = A.mel_len(Tn)
        mm = torch.zeros(1, 1, A.TPAD, 4096)
        mm[0, 0, :Tn] = w["m"].float()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(mm.to(torch.bfloat16), dtype=T.BF16, layout=T.TILE), wbuf)
        g = torch.Generator().manual_seed(M.derive_seed(seed, "dit", ci))
        noise = torch.randn((1, 128, L), generator=g)[0]
        t_ = time.time()
        ac.setup_window(wbuf, 0, Tn, first, prev, noise)
        ac.solve(); ttnn.synchronize_device(dev)
        tdit += time.time() - t_
        t_ = time.time()
        lt, rt = M.crop_bounds(first, last)
        waves.append(fdav(L, (lt, L * 512 - rt)))
        tdav += time.time() - t_
        if t_first is None:
            t_first = time.time() - st["t"]
        if last:
            break
        cp = ttnn.clone(ac.x); ttnn.copy(cp, prev); ttnn.deallocate(cp)
        ci += 1
    w44 = torch.cat(waves, 1)
    w32 = rs(w44)
    t_end = time.time()
    tm = wait(d / "ar_done.pt")
    tm.update({"name": spec["name"], "dit_s": tdit, "dav_s": tdav, "ac_wait_s": waitt, "wall_s": t_end - st["t"],
               "audio_s": w32.shape[-1] / 32000, "first_window_s": t_first, "tail_s": t_end - tm["t_ar_end"],
               "dit_ms_per_step": tdit / (ci + 1) / 30 * 1000, "t_start_epoch": st["t"], "t_end_epoch": t_end})
    tm["rtf"] = tm["wall_s"] / tm["audio_s"]
    sf.write(out / f"{spec['name']}.wav", w32.T.numpy(), 32000)
    json.dump(dict(spec, settings={"pipeline": os.environ.get("MM3_PIPE_LABEL", "2-card stage pipeline: AR on device 0, DiT + DAV on device 3"),
                                   "weights": os.environ.get("MM3_WDT", "bfp8")}, timing=tm, commit=commit),
              open(out / f"{spec['name']}.json", "w"), indent=1)
    results.append(tm)
    memstat(f"after_song_{spec['name']}")
    log(f"SONG {spec['name']}: {tm['audio_s']:.1f}s audio, wall {tm['wall_s']:.1f}s (RTF {tm['rtf']:.2f}); AR {tm['ar_s']:.1f}s "
        f"({tm['ms_per_frame']:.1f} ms/frame), DiT {tdit:.1f}s, DAV {tdav:.1f}s, tail after AR {tm['tail_s']:.1f}s, first window at {t_first:.1f}s")
json.dump({"runs": results, "memstats": mem_rows, "t_launch_epoch": T_LAUNCH},
          open(out / (f"timing_{pipe.name}.json" if a.follow else "timing.json"), "w"), indent=1)
ttnn.close_mesh_device(dev)
print("PIPE_AC_DONE")
