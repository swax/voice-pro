# 02 Ambient Mixing Dubbing

`tools/02_dub_ambient.py` is the ambient-preserve version of the lean
Japanese-to-English dubbing PoC. It follows the Voice-Pro preserve/mix path:

1. Extract the original video audio.
2. Split it with Demucs into `vocals.wav` and `no_vocals.wav`.
3. Transcribe the vocal stem with faster-whisper.
4. Translate the subtitle events to English.
5. Generate a timed English Edge-TTS track.
6. Mix the English TTS track with the Demucs `no_vocals` background stem.
7. Replace the video's audio with that mixed track.

Shared pipeline helpers live in `tools/dub_utils.py`; later scripts reuse those
helpers instead of importing from this CLI.

## Setup

```bash
python3 -m venv .venv-dub
.venv-dub/bin/python -m pip install -r requirements-02-dub-ambient.txt
```

`ffmpeg` and `ffprobe` must be available on `PATH`.

Demucs also needs model weights. By default, `--demucs-repo auto` uses local
weights in `model/demucs` when `.th` files are present. If they are not present,
the script lets Demucs use its normal remote download/cache path.

## Run

```bash
.venv-dub/bin/python tools/02_dub_ambient.py samples/test_a.mp4 samples/test_b.mp4 --source-language ja --target-language en --model small --compute-type int8 --demucs-device cpu --overwrite
```

Outputs are written under `workspace/dub-full/`. Each video folder contains the
extracted source audio, Demucs stems, source and translated SRT files, English
TTS audio, the mixed preserve-background audio, and the final dubbed MP4.

Useful mix controls:

```bash
--voice-gain 2 --background-gain -4
```

Useful Demucs controls:

```bash
--demucs-model htdemucs_ft --demucs-device cuda --demucs-shifts 2
```

Next diagnostic step: `tools/README-03-dub-speaker-labels.md`.
