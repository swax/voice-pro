# 01 Lean Dubbing

This is a lightweight Japanese-to-English dubbing proof of concept for local
sample videos. It avoids the full Voice-Pro Gradio/CosyVoice setup and uses:

- `faster-whisper` for Japanese transcription
- `deep-translator` for Japanese-to-English subtitles
- `edge-tts` for English speech synthesis
- `ffmpeg` for audio extraction and MP4 muxing

## Setup

```bash
python3 -m venv .venv-dub
.venv-dub/bin/python -m pip install -r requirements-01-dub-lean.txt
```

`ffmpeg` and `ffprobe` must be available on `PATH`.

## Run

```bash
.venv-dub/bin/python tools/01_dub_lean.py samples/test_a.mp4 samples/test_b.mp4 --source-language ja --target-language en --model small --compute-type int8 --overwrite
```

Outputs are written under `workspace/lean-dub/`.

This PoC replaces the original audio with English TTS. It does not preserve or
mix background audio; that path requires source separation such as Demucs.

Pipeline ladder:

```text
01_dub_lean.py -> 02_dub_ambient.py -> 03_dub_speaker_labels.py -> 04_dub_voice_cloning.py
```

For the Demucs preserve/mix path, use `tools/02_dub_ambient.py`; see
`tools/README-02-dub-ambient.md`.
