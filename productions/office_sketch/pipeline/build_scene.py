"""Build the complete shot file: set + characters + animation + camera + render settings.

usage: python3 build_scene.py <out.blend>
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import story as S

t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
import build_set, build_chars, animate

sc = bpy.context.scene
sc.render.fps = S.FPS
sc.frame_start = 1
sc.frame_end = S.N_FRAMES

props = build_set.build()
armA, armB = build_chars.build()
print("built set+chars", time.time() - t0, flush=True)

# camera: phone-like vertical wide angle
cd = bpy.data.cameras.new("cam")
cd.lens = 24
cd.sensor_width = 36
cd.sensor_fit = "AUTO"
cd.clip_start = 0.05
cd.clip_end = 60
cam = bpy.data.objects.new("CAM", cd)
sc.collection.objects.link(cam)
sc.camera = cam

# world: dim neutral ambience
w = bpy.data.worlds.new("world")
w.use_nodes = True
bg = w.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.03, 0.032, 0.036, 1)
bg.inputs[1].default_value = 0.6
sc.world = w

# render settings
r = sc.render
r.engine = "CYCLES"
r.resolution_x = 1080
r.resolution_y = 1920
r.resolution_percentage = 50
r.use_motion_blur = False  # whip blur is added in compositing (assemble.py)
r.motion_blur_shutter = 0.5
r.use_persistent_data = True
r.film_transparent = False
cy = sc.cycles
cy.device = "CPU"
cy.samples = 8
cy.adaptive_threshold = 0.05
cy.use_adaptive_sampling = True
cy.use_denoising = True
cy.denoiser = "OPENIMAGEDENOISE"
cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
cy.max_bounces = 3
cy.diffuse_bounces = 2
cy.glossy_bounces = 1
cy.transmission_bounces = 4
cy.transparent_max_bounces = 6
cy.volume_bounces = 0
cy.caustics_reflective = False
cy.caustics_refractive = False
cy.blur_glossy = 1.0
cy.sample_clamp_indirect = 6.0
cy.use_light_tree = True
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = 0.0
# emissive ring meshes are visible but lit by matching area lights
for m in bpy.data.materials:
    if m.name.startswith(("ring_led", "panel_led", "fridge_light")):
        try:
            m.cycles.emission_sampling = "NONE"
        except Exception:
            pass
for ob in bpy.data.objects:
    if ob.type == "CURVES":
        ob.data.attributes  # ensure
sc.cycles_curves.shape = "RIBBONS"
sc.cycles_curves.subdivisions = 2

t1 = time.time()
chars = animate.run(cam)
print("animated", time.time() - t1, flush=True)

out = sys.argv[-1] if sys.argv[-1].endswith(".blend") else "/tmp/scene.blend"
bpy.ops.wm.save_as_mainfile(filepath=out, compress=False)
print("saved", out, "total", time.time() - t0, flush=True)
