# mm3 stage pipeline, stage 1 (device 0): prompt -> AR frames; publishes each 200-frame window's condition mixes
# to <pipe>/<song>/w<ci>.pt as soon as the window is complete (acoustic stage on device 3: pipe_ac.py).
import argparse, json, os, time
from pathlib import Path
import torch, ttnn
import mm3_model as M
import mm3_tt as T
import mm3_arx as X
import mm3_dit as D

ap = argparse.ArgumentParser()
ap.add_argument("songs"); ap.add_argument("pipe")
ap.add_argument("--only", default=""); ap.add_argument("--max-frames", type=int, default=7550)
ap.add_argument("--queue", default="", help="shared claim dir (production batch, mm4); the songs this AR claims are listed "
                "in order in <pipe>/seq/NNNN.json for pipe_ac.py --follow")
a = ap.parse_args()
songs = json.load(open(a.songs))
for s_ in songs:            # production lists may give length_s instead of max_frames (25 frames per second)
    if "max_frames" not in s_:
        s_["max_frames"] = min(7550, int(round(25 * float(s_.get("length_s", 180)))))
if a.only:
    keep = set(a.only.split(",")); songs = [s for s in songs if s["name"] in keep]
pipe = Path(a.pipe); pipe.mkdir(parents=True, exist_ok=True)
for f in list(pipe.glob("*/*.pt")) + list(pipe.glob("seq/*.json")):          # clear the previous run before anything else
    f.unlink()
(pipe / "seq").mkdir(exist_ok=True)
log = lambda *x: print(time.strftime("%H:%M:%S"), "[AR]", *x, flush=True)  # noqa: E731
NFMAX = a.max_frames + 64
MAXS = ((NFMAX + X.MusicAR.PF_BUCKETS[-1] + 127) // 128) * 128      # prompt <= the largest prefill bucket
if T.TP > 1:                        # TP: frame generation over the 1 x TP mesh (devices 0 + 3), FABRIC_1D
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, T.TP), l1_small_size=1 << 15, trace_region_size=256 << 20)
st = D.load_dit_state()
cw = torch.softmax(st["cond_layer_logits"].float(), 0)
del st
t0 = time.time()
ar = X.MusicAR(dev, max_seq=MAXS, nframes_max=NFMAX, cond_w=cw, log=log)
ar.set_counters(0, 0); ar.pre_step(); ar.frame(); ttnn.synchronize_device(dev)
ar.warm_prefill()
ar.window_mix(0, 0, 200)            # compile the window read before the capture
ar.capture()
log(f"ready {time.time() - t0:.0f}s")


def memstat(tag):
    """allocated bytes per bank on every card of the mesh (the no-allocation-after-capture gate)"""
    ttnn.synchronize_device(dev)
    r = {"tag": tag}
    for bt in (ttnn.BufferType.DRAM, ttnn.BufferType.L1):
        r[str(bt).split(".")[-1]] = ttnn.get_memory_view(dev, bt).total_bytes_allocated_per_bank
    log("MEMSTAT", json.dumps(r))


memstat("after_capture")


def put(d, name, obj):
    tmp = d / (name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, d / name)


for f in pipe.glob("ALL_AR_DONE.pt"):
    f.unlink()
nseq = 0
for spec in songs:
    if a.queue:
        try:
            os.makedirs(Path(a.queue) / "claims" / spec["name"])
        except FileExistsError:
            continue
        open(Path(a.queue) / "claims" / spec["name"] / "owner", "w").write(f"pipe_ar {a.pipe} TP={T.TP} {time.time():.3f}")
    d = pipe / spec["name"]; d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*"):
        f.unlink()
    ts = time.time()
    put(d, "start.pt", {"t": ts, "spec": spec})
    json.dump({"k": nseq, "name": spec["name"], "t": ts}, open(pipe / "seq" / f"{nseq:04d}.tmp", "w"))
    os.replace(pipe / "seq" / f"{nseq:04d}.tmp", pipe / "seq" / f"{nseq:04d}.json")
    nseq += 1
    ids = M.tokenize(M.build_prompt(spec["caption"], spec["lyrics"]))
    sseed = M.derive_sampling_seed("minimax-ttm-ar", int(spec["seed"]))
    state = {"next": 0}

    def progress(P, emitted):
        while emitted >= 100 * state["next"] + 201:          # window ci = frames [100 ci, 100 ci + 200), not the last
            ci = state["next"]
            put(d, f"w{ci:03d}.pt", {"ci": ci, "s0": 100 * ci, "T": 200, "first": ci == 0, "last": False,
                                     "m": ar.window_mix(P, 100 * ci, 200), "t": time.time()})
            state["next"] += 1
    F, P, tm = ar.generate(ids, M.uncond_ids(ids), sseed, int(spec["max_frames"]), on_progress=progress)
    wins = M.chunk_windows(F)
    for (ci, s0, e0, first, last) in wins:
        if ci < state["next"]:
            continue
        put(d, f"w{ci:03d}.pt", {"ci": ci, "s0": s0, "T": e0 - s0, "first": first, "last": last,
                                 "m": ar.window_mix(P, s0, e0 - s0), "t": time.time()})
    tm.update({"prompt_tokens": P, "windows": len(wins), "t_ar_end": time.time(), "t_start": ts})
    put(d, "ar_done.pt", tm)
    memstat(f"after_song_{spec['name']}")
    log(f"{spec['name']}: {F} frames, AR {tm['ar_s']:.1f}s ({tm['ms_per_frame']:.1f} ms/frame), prefill {tm['prefill_s']:.2f}s")
put(pipe, "ALL_AR_DONE.pt", {"t": time.time(), "n": nseq})
ttnn.close_mesh_device(dev)
if T.TP > 1:
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print("PIPE_AR_DONE")
