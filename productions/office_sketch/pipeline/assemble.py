"""Assemble the final film from rendered frames.

python3 assemble.py frames_dir reference_video out.mp4 [workdir]

* whip pans: frames inside story.WHIPS get a centred temporal blur (camera motion
  blur is not rendered, it is synthesised here from neighbouring frames);
* 2x Lanczos upscale of the 540x960 render to 1080x1920 with a light unsharp mask;
* H.264 30 fps + the ORIGINAL audio track of the reference video (copied, padded with
  silence to the picture length). No reference picture is used.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from story import WHIPS  # noqa: E402

FPS = 30
frames_dir, ref, out = sys.argv[1], sys.argv[2], sys.argv[3]
work = sys.argv[4] if len(sys.argv) > 4 else os.path.join(os.path.dirname(os.path.abspath(out)), "comp")
os.makedirs(work, exist_ok=True)

files = sorted(f for f in os.listdir(frames_dir) if f.startswith("f") and f.endswith(".png") and "tmp" not in f)
nums = [int(f[1:5]) for f in files]
first, last = nums[0], nums[-1]
assert nums == list(range(first, last + 1)), "missing frames"


def path(n):
    n = min(max(n, first), last)
    return os.path.join(frames_dir, f"f{n:04d}.png")


def whip_strength(n):
    t = (n - 1) / FPS
    s = 0.0
    for a, b in WHIPS:
        if a - 0.05 <= t <= b + 0.05:
            # ramp in/out so the blur peaks mid-whip
            u = (t - a) / max(b - a, 1e-3)
            s = max(s, float(np.clip(1.0 - abs(u - 0.5) * 1.4, 0.35, 1.0)))
    return s


cache = {}


def load(n):
    n = min(max(n, first), last)
    if n not in cache:
        if len(cache) > 16:
            cache.pop(next(iter(cache)))
        cache[n] = np.asarray(Image.open(path(n)).convert("RGB"), dtype=np.float32)
    return cache[n]


blurred = 0
for i, n in enumerate(nums):
    dst = os.path.join(work, f"c{i:05d}.png")
    s = whip_strength(n)
    if s <= 0:
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.abspath(path(n)), dst)
        continue
    r = int(round(1 + 3 * s))  # 1..4 frames each side
    w = np.array([1.0 - abs(k) / (r + 1) for k in range(-r, r + 1)])
    acc = sum(wk * load(n + k) for wk, k in zip(w, range(-r, r + 1))) / w.sum()
    if os.path.lexists(dst):
        os.remove(dst)
    Image.fromarray(np.clip(acc + 0.5, 0, 255).astype(np.uint8)).save(dst)
    blurred += 1
print("frames", len(nums), "whip-blurred", blurred)

dur = len(nums) / FPS
cmd = [
    "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(work, "c%05d.png"),
    "-i", ref, "-map", "0:v", "-map", "1:a",
    "-vf", "scale=1080:1920:flags=lanczos,unsharp=5:5:0.35:5:5:0.0,format=yuv420p",
    "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high", "-r", str(FPS),
    "-af", f"apad=whole_dur={dur:.3f}", "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.3f}",
    "-movflags", "+faststart", out,
]
print(" ".join(cmd))
subprocess.run(cmd, check=True)
print("written", out)
if shutil.which("ffprobe"):
    subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,r_frame_rate,duration",
                    "-of", "compact", out])
