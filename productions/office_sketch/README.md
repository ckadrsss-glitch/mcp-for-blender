# Office sketch — 3D reconstruction

Stylised 3D remake of `reference_29MB.MP4` (85.1 s, 9:16), built entirely procedurally with Blender 5.3 (`bpy`).

- `docs/01_storyboard.md` — shot-by-shot storyboard (frame ranges, action, camera, comedic beats)
- `docs/02_technical_plan.md` — pipeline and key decisions
- `pipeline/` — all code:
  - `mocap.py`, `classify.py`, `audio.py` — analysis of the reference (MediaPipe pose/face, who-is-on-screen, audio features)
  - `build_set.py`, `build_chars.py` — set and characters (rigs, hair curves, clothing)
  - `story.py` — blocking, contacts, gaze, camera keys; `animate.py` — animation engine
  - `build_scene.py` — builds the complete .blend; `render_frames.py`, `previz.py`, `render_chunk.py` — rendering (resumable worker)
  - `assemble.py` — whip-pan blur, 2x Lanczos upscale to 1080x1920, H.264 30 fps + original audio
- `data/` — extracted mocap / audio features used by the animation

Build: `cd pipeline && python3 build_scene.py /path/scene.blend`

Final render (Cycles CPU, 540x960, 8 spp + OpenImageDenoise, ~9 s/frame on 4 cores):

```
python3 render_chunk.py /path/scene.blend /path/frames 0 1 4      # resumable; rerun to continue
python3 assemble.py /path/frames reference_29MB.MP4 office_sketch.mp4
```
