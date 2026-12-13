# Office sketch — 3D reconstruction

Stylised 3D remake of `reference_29MB.MP4` (85.1 s, 9:16), built entirely procedurally with Blender 5.3 (`bpy`).

- `docs/01_storyboard.md` — shot-by-shot storyboard (frame ranges, action, camera, comedic beats)
- `docs/02_technical_plan.md` — pipeline and key decisions
- `pipeline/` — all code:
  - `mocap.py`, `classify.py`, `audio.py` — analysis of the reference (MediaPipe pose/face, who-is-on-screen, audio features)
  - `build_set.py`, `build_chars.py` — set and characters (rigs, hair curves, clothing)
  - `story.py` — blocking, contacts, gaze, camera keys; `animate.py` — animation engine
  - `build_scene.py` — builds the complete .blend; `render_frames.py`, `previz.py`, `render_chunk.py` — rendering
- `data/` — extracted mocap / audio features used by the animation

Build: `cd pipeline && python3 build_scene.py /path/scene.blend`
