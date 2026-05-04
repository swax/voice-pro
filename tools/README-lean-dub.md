# Lean Dubbing PoC

This is a lightweight Japanese-to-English dubbing proof of concept for local
sample videos. It avoids the full Voice-Pro Gradio/CosyVoice setup and uses:

- `faster-whisper` for Japanese transcription
- `deep-translator` for Japanese-to-English subtitles
- `edge-tts` for English speech synthesis
- `ffmpeg` for audio extraction and MP4 muxing

## Setup

```bash
python3 -m venv .venv-dub
.venv-dub/bin/python -m pip install -r requirements-lean-dub.txt
```

`ffmpeg` and `ffprobe` must be available on `PATH`.

## Run

```bash
.venv-dub/bin/python tools/dub_lean.py samples/test_a.mp4 samples/test_b.mp4 --model small --compute-type int8 --overwrite
```

Outputs are written under `workspace/lean-dub/`.

This PoC replaces the original audio with English TTS. It does not preserve or
mix background audio; that path requires source separation such as Demucs.
