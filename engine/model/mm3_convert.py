# mm3: build (or complete) the MiniMax-Music3 weight cache for the card from the HF checkpoint (rev 1b525ccb), then
# print the host command that writes SHA256SUMS per dtype folder and verifies it from disk (sha256sum verification).
#   CARDS=0 ./run.sh "python model/mm3_convert.py"          [MM3_CACHE=/mnt/nvme/ep6-mm3-cache by default]
#   MM3_WDT=bf16 ... builds the BF16 reference set (bf16/ folder) instead of the BFP8 preset.
# Every loader (mm3_tt.wget) writes <cache>/<dtype>/<name>.tensorbin on a miss and reads it afterwards; this script
# just instantiates every stage once. The writer refuses a cache folder on the root filesystem.
import os, subprocess, sys, time
import torch, ttnn
import mm3_tt as T
import mm3_arx as X
import mm3_dit as D
import mm3_dav as V
import mm3_ditx as A

t0 = time.time()
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1 << 15, trace_region_size=0)
st = D.load_dit_state()
cw = torch.softmax(st["cond_layer_logits"].float(), 0)
ar = X.MusicAR(dev, max_seq=1024, nframes_max=64, cond_w=cw, log=print)
dit = D.TTDiT(dev, st=st, log=print)
ac = A.Acoustic(dev, dit, V.TTDAV(dev), log=print)
ttnn.close_mesh_device(dev)
built = sum(1 for _, b in T.CACHE_LOG if b)
print(f"cache {T.CACHE}: {len(T.CACHE_LOG)} tensors, {built} built now, {time.time() - t0:.0f}s", flush=True)
subs = sorted({os.path.dirname(p) for p, _ in T.CACHE_LOG})
print("now verify from disk on the host (verify_new.sh is not mounted in the container):")
for sub in subs:
    print(f"  sha256sum {sub} '*.tensorbin'")
print("CONVERT_DONE")
