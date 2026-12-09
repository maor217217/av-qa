"""Lip-sync check (free): how far a talking head's mouth motion is from the voice (useful for AI avatars / dubbing).
Mouth motion = frame-to-frame change in the mouth area; voice = loudness envelope; both at 25 fps.
Cross-correlation inside the given windows finds the lag. lag > 0 = the lips come AFTER the voice.
Usage: python -W ignore lipsync_lag.py <video.mp4> <audio> [--ranges a-b,c-d] [--mouth x,y,w,h]
(default --mouth 495,580,70,50 is just a starting point - pass the mouth box of your own video)"""
import argparse, subprocess, sys
import numpy as np

FPS = 25


def video_motion(path, box, mode="open"):
    """mode open: how dark the lip box is (an open mouth is dark inside) - in phase with loud vowels.
    mode motion: frame-to-frame change (peaks on opening AND closing, so it leads the sound by nature)."""
    x, y, w, h = box
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={FPS},crop={w}:{h}:{x}:{y},format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    if mode == "open":
        return -np.percentile(fr.reshape(len(fr), -1), 20, axis=1)
    m = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
    return np.concatenate([[0], m])


def audio_env(path):
    sr = 16000
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    hop = sr // FPS
    n = len(a) // hop
    rms = np.sqrt((a[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-9)
    return rms


def lag_in(vm, ae, a, b, maxlag=10):
    i0, i1 = int(a * FPS), int(b * FPS)
    best, bl = -9, 0
    for L in range(-maxlag, maxlag + 1):
        j0, j1 = i0 + L, i1 + L
        if j0 < 0 or j1 > len(vm) or i1 > len(ae):
            continue
        x = vm[j0:j1] - vm[j0:j1].mean(); y = ae[i0:i1] - ae[i0:i1].mean()
        d = np.sqrt((x * x).sum() * (y * y).sum())
        if d == 0:
            continue
        c = float((x * y).sum() / d)
        if c > best:
            best, bl = c, L
    return bl / FPS, best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("audio")
    ap.add_argument("--ranges", default="")
    ap.add_argument("--mouth", default="495,580,70,50")
    ap.add_argument("--mode", default="open", choices=["open", "motion"])
    o = ap.parse_args()
    vm = video_motion(o.video, [int(v) for v in o.mouth.split(",")], o.mode)
    ae = audio_env(o.audio)
    n = min(len(vm), len(ae))
    rngs = [tuple(map(float, r.split("-"))) for r in o.ranges.split(",") if r] or [(0, n / FPS)]
    lags = []
    for a, b in rngs:
        L, c = lag_in(vm, ae, a, min(b, n / FPS - 0.5))
        lags.append(L)
        print(f"{a:6.2f}-{b:6.2f}  lag {L*1000:+5.0f} ms  corr {c:.2f}")
    print(f"median lag {np.median(lags)*1000:+.0f} ms over {len(lags)} windows")
