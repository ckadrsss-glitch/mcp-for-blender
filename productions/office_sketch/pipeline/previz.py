"""Fast previz frames: python3 previz.py scene.blend outdir step [engine] [start] [end] [pct]"""
import sys, bpy, os
a = sys.argv
blend, outdir, step = a[1], a[2], int(a[3])
eng = a[4] if len(a) > 4 else "BLENDER_WORKBENCH"
start = int(a[5]) if len(a) > 5 else 1
end = int(a[6]) if len(a) > 6 else 2553
pct = int(a[7]) if len(a) > 7 else 25
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
sc.render.engine = eng
sc.render.resolution_percentage = pct
sc.render.use_motion_blur = False
if eng == "BLENDER_WORKBENCH":
    sh = sc.display.shading
    sh.light = "STUDIO"
    sh.color_type = "MATERIAL"
    sh.show_shadows = True
    sc.display.shading.show_cavity = False
else:
    sc.cycles.samples = 8
os.makedirs(outdir, exist_ok=True)
for f in range(start, end + 1, step):
    sc.frame_set(f)
    sc.render.filepath = os.path.join(outdir, f"f{f:04d}.png")
    bpy.ops.render.render(write_still=True)
