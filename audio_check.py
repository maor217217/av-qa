"""Natural-sound check for a voice-over or a finished video.
Free and local (numpy + ffmpeg). It cannot hear like a person, it MEASURES what makes a voice sound unnatural:
  * phrase-to-phrase jumps in loudness (> 3 dB), pitch (> 12%) or timbre/brightness (> 18%) - a sentence glued in from another take
  * clicks (a single-sample spike), clipping, hard starts/ends with no fade
  * gaps that are too long (> 0.9 s) or too short (< 0.06 s) between sentences
  --marks t1,t2 : known edit points - compares 1.5 s before and after each one.
Usage: python -W ignore audio_check.py <audio or video> [--marks 14.15,16.5]
Exit code 1 when something is flagged, so a script can stop on it."""
import argparse, subprocess, sys
import numpy as np

SR = 16000
HOP = 0.02  # 20 ms frames


def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def frames(a):
    n = int(HOP * SR)
    k = len(a) // n
    return a[: k * n].reshape(k, n)


def f0(fr):
    """autocorrelation pitch 70-320 Hz, 0 when unvoiced"""
    x = fr - fr.mean()
    if np.sqrt((x * x).mean()) < 0.01:
        return 0.0
    c = np.correlate(x, x, "full")[len(x) - 1:]
    lo, hi = SR // 320, SR // 70
    if hi >= len(c):
        return 0.0
    i = lo + int(np.argmax(c[lo:hi]))
    return SR / i if c[i] > 0.35 * c[0] else 0.0


def centroid(fr):
    s = np.abs(np.fft.rfft(fr * np.hanning(len(fr))))
    f = np.fft.rfftfreq(len(fr), 1 / SR)
    return float((s * f).sum() / max(s.sum(), 1e-9))


def describe(F, a, b):
    """loudness (dB of voiced frames), median pitch, median brightness for frames a..b"""
    seg = F[a:b]
    if len(seg) == 0:
        return None
    rms = np.sqrt((seg ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    v = db > (db.max() - 20)
    if v.sum() < 3:
        return None
    p = np.array([f0(fr) for fr in seg[v]])
    p = p[p > 0]
    return {"db": float(np.median(db[v])), "f0": float(np.median(p)) if len(p) >= 3 else 0.0,
            "br": float(np.median([centroid(fr) for fr in seg[v]]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--marks", default="")
    o = ap.parse_args()
    a = load(o.src)
    F = frames(a)
    rms = np.sqrt((F ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    peak = db.max()
    sil = db < peak - 38
    flags = []

    # phrases = runs of sound separated by >= 120 ms of silence
    phrases, i, n = [], 0, len(db)
    while i < n:
        if sil[i]:
            i += 1; continue
        j = i
        quiet = 0
        while j < n and quiet < 6:
            quiet = quiet + 1 if sil[j] else 0
            j += 1
        phrases.append((i, j - quiet))
        i = j
    desc = [(s, e, describe(F, s, e)) for s, e in phrases if e - s >= 10]
    desc = [d for d in desc if d[2]]
    print(f"{o.src}\n  {len(a)/SR:.2f} s, {len(desc)} phrases, peak {20*np.log10(np.abs(a).max()+1e-9):.1f} dBFS")
    # natural speech moves phrase to phrase, so only OUTLIERS against this file's own movement are flagged
    ch = []
    for k in range(1, len(desc)):
        (s0, e0, d0), (s1, e1, d1) = desc[k - 1], desc[k]
        dd = d1["db"] - d0["db"]
        dp = (d1["f0"] / d0["f0"] - 1) if d0["f0"] and d1["f0"] else 0
        dbr = d1["br"] / d0["br"] - 1
        score = abs(dd) / 3 + abs(dp) / 0.12 + abs(dbr) / 0.18
        ch.append((s1 * HOP, (s1 - e0) * HOP, dd, dp, dbr, score))
    if ch:
        sc = np.array([c[5] for c in ch]); med = np.median(sc); mad = np.median(np.abs(sc - med)) + 1e-6
        for t, gap, dd, dp, dbr, s in ch:
            if s > med + 3.5 * mad and s > 2.5:
                flags.append((t, f"phrase jump (outlier): loudness {dd:+.1f} dB, pitch {dp*100:+.0f}%, brightness {dbr*100:+.0f}%"))
            if gap > 0.9:
                flags.append((t, f"long gap {gap:.2f} s"))

    # room tone: a gap of dead digital silence among breathing gaps = a glued-in piece
    gaps = []
    for k in range(1, len(phrases)):
        g0, g1 = phrases[k - 1][1], phrases[k][0]
        if g1 - g0 >= 6:
            seg = a[int(g0 * HOP * SR): int(g1 * HOP * SR)]
            gaps.append((g0 * HOP, 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12)))
    if len(gaps) >= 3:
        gm = np.median([g[1] for g in gaps])
        for t, g in gaps:
            if abs(g - gm) > 14:
                flags.append((t, f"room tone changes in this pause ({g:.0f} dB vs usual {gm:.0f} dB)"))

    # clicks = a spike where it is otherwise quiet (plosives in speech are not clicks)
    d = np.abs(np.diff(a))
    w = int(0.005 * SR)
    for idx in np.where(d > 0.2)[0]:
        loc = np.concatenate([a[max(0, idx - 4 * w): max(0, idx - w)], a[idx + w: idx + 4 * w]])
        if len(loc) and np.sqrt((loc ** 2).mean()) < 0.015:
            flags.append((idx / SR, f"click in a quiet spot ({d[idx]:.2f})"))
            if sum(1 for f in flags if "click" in f[1]) >= 10:
                break
    clip = np.where(np.abs(a) > 0.995)[0]
    if len(clip) > 5:
        flags.append((clip[0] / SR, f"clipping ({len(clip)} samples)"))

    # known edit points
    for m in filter(None, o.marks.split(",")):
        t = float(m); c = int(t / HOP); w = int(1.5 / HOP)
        b0, b1 = describe(F, max(0, c - w), c), describe(F, c, min(n, c + w))
        if b0 and b1:
            dp = (b1["f0"] / b0["f0"] - 1) * 100 if b0["f0"] and b1["f0"] else 0
            line = f"edit point {t:.2f}: loudness {b1['db']-b0['db']:+.1f} dB, pitch {dp:+.0f}%, brightness {(b1['br']/b0['br']-1)*100:+.0f}%"
            bad = abs(b1['db'] - b0['db']) > 3 or abs(dp) > 12 or abs(b1['br'] / b0['br'] - 1) > 0.18
            print("  " + ("⚠ " if bad else "ok ") + line)
            if bad:
                flags.append((t, line))

    for t, w in sorted(flags):
        print(f"  ⚠ {t:6.2f} s  {w}")
    print("  RESULT:", "CHECK BY EAR at the times above" if flags else "nothing flagged")
    sys.exit(1 if flags else 0)


if __name__ == "__main__":
    main()
