"""Resumable final render worker.

python3 render_chunk.py scene.blend outdir worker_index n_workers threads [first last]
Renders every frame f with (f - first) % n_workers == worker_index, skipping frames
whose PNG already exists, so any number of restarts continue where they stopped.
"""
import os
import sys
import time

import bpy

a = sys.argv
blend, outdir, wi, nw, threads = a[1], a[2], int(a[3]), int(a[4]), int(a[5])
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
first = int(a[6]) if len(a) > 6 else sc.frame_start
last = int(a[7]) if len(a) > 7 else sc.frame_end
sc.render.threads_mode = "FIXED"
sc.render.threads = threads
os.makedirs(outdir, exist_ok=True)
for f in range(first, last + 1):
    if (f - first) % nw != wi:
        continue
    out = os.path.join(outdir, f"f{f:04d}.png")
    if os.path.exists(out):
        continue
    sc.frame_set(f)
    sc.render.filepath = out + ".tmp.png"
    t = time.time()
    bpy.ops.render.render(write_still=True)
    os.replace(out + ".tmp.png", out)
    print("DONE", f, round(time.time() - t, 1), flush=True)
