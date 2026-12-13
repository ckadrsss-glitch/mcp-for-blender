"""Render selected frames: python3 render_frames.py scene.blend outdir pct samples f1 f2 ..."""
import sys, bpy, os, time
a = sys.argv
blend, outdir, pct, spp = a[1], a[2], int(a[3]), int(a[4])
frames = [int(x) for x in a[5:]]
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
sc.render.resolution_percentage = pct
sc.cycles.samples = spp
sc.render.threads_mode = "AUTO"
os.makedirs(outdir, exist_ok=True)
for f in frames:
    sc.frame_set(f)
    sc.render.filepath = os.path.join(outdir, f"r{f:04d}.png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print("FRAME", f, round(time.time() - t, 1), flush=True)
