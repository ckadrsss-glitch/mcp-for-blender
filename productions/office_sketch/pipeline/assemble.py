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


def gray_small(img):
    g = img.mean(axis=2)
    return g[::4, ::4]


def shift(a, b):
    """Translation (pixels, full res) that maps a onto b."""
    ga, gb = gray_small(a), gray_small(b)
    win = np.outer(np.hanning(ga.shape[0]), np.hanning(ga.shape[1]))
    fa, fb = np.fft.fft2((ga - ga.mean()) * win), np.fft.fft2((gb - gb.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-6
    c = np.abs(np.fft.ifft2(r))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape
    if iy > h // 2:
        iy -= h
    if ix > w // 2:
        ix -= w
    return ix * 4.0, iy * 4.0


def smear(img, dx, dy):
    L = max(abs(dx), abs(dy))
    steps = int(min(120, max(1, L)))
    if steps <= 1:
        return img
    pad = int(L / 2) + 2
    P = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    h, w = img.shape[:2]
    acc = np.zeros_like(img)
    for k in range(steps):
        u = k / (steps - 1) - 0.5
        ox, oy = int(round(u * dx)), int(round(u * dy))
        acc += P[pad + oy:pad + oy + h, pad + ox:pad + ox + w]
    return acc / steps


blurred = 0
for i, n in enumerate(nums):
    dst = os.path.join(work, f"c{i:05d}.png")
    s = whip_strength(n)
    if s <= 0:
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.abspath(path(n)), dst)
        continue
    # image motion between neighbours (phase correlation), then a directional smear
    # along it over ~one frame interval: a continuous blur instead of ghost copies
    dx, dy = shift(load(n - 1), load(n + 1))
    dx, dy = dx * 0.5 * s * 1.2, dy * 0.5 * s * 1.2
    acc = smear(load(n), dx, dy)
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
