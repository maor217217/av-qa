# av-qa

Two small, free, local checks for short-form video with a voice-over or an AI avatar. They don't hear or see like a person - they **measure** the things that make a video feel off, so you know exactly where to listen or look before you publish.

Only needs Python 3.9+, `numpy` and `ffmpeg` on your PATH. No API keys, nothing leaves your machine.

## audio_check.py - does the voice sound natural?

Flags:
- phrase-to-phrase jumps in loudness (> 3 dB), pitch (> 12%) or brightness (> 18%) - usually a sentence glued in from another take or another TTS generation
- clicks, clipping, hard starts/ends with no fade
- gaps between sentences that are too long (> 0.9 s) or too short (< 0.06 s)

```bash
python -W ignore audio_check.py voice.wav
python -W ignore audio_check.py final.mp4 --marks 14.15,16.5   # compare 1.5 s around known edit points
```
Exit code 1 when something is flagged, so a pipeline can stop on it.

## lipsync_lag.py - are the lips in sync with the voice?

Compares mouth motion (inside a mouth box) with the voice loudness envelope at 25 fps and finds the lag by cross-correlation. `lag > 0` means the lips come after the voice.

```bash
python -W ignore lipsync_lag.py avatar.mp4 voice.wav --ranges 0-2,10-12 --mouth 495,580,70,50
```

## Why

Built while editing Hebrew short-form videos with AI voices and avatars, where a re-generated sentence or a lagging avatar is easy to miss on a phone speaker. Works for any language.

## License

MIT
