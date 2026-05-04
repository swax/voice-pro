# 03 Speaker Labels

`tools/03_dub_speaker_labels.py` is the experimental speaker-label diagnostic layer on
top of the full preserve/mix dubber. It is meant to sit between ambient-preserve
dubbing and a later cloned-voice renderer:

```text
01_dub_lean.py -> 02_dub_ambient.py -> 03_dub_speaker_labels.py -> 04_dub_voice_cloning.py
```

It keeps the same audio path as `tools/02_dub_ambient.py`:

1. Extract original audio.
2. Split vocals and background with Demucs.
3. Transcribe the vocal stem.
4. Translate captions.
5. Assign each subtitle event to a speaker bucket.
6. Write reviewable speaker artifacts.
7. Generate per-speaker Edge-TTS audio and mix it with the `no_vocals` stem.
8. Replace the video's audio.

`--speaker-method speechbrain` uses SpeechBrain ECAPA speaker embeddings and is
the better local bucketing path for cloned-voice prep. It may download model
weights from Hugging Face on the first run. The fallback `--speaker-method
embeddings` is lighter and fully local, but it only computes simple spectral
features from each ASR turn.

Shared extraction, Demucs, ASR, translation, TTS, mixing, and muxing helpers
live in `tools/dub_utils.py`.

## Setup

```bash
python3 -m venv .venv-dub
.venv-dub/bin/python -m pip install -r requirements-03-dub-speaker-labels.txt
```

For stronger diarization, install `pyannote.audio`, accept the model terms on
Hugging Face, and pass `--speaker-method pyannote --hf-token ...`.

## Run

```bash
.venv-dub/bin/python tools/03_dub_speaker_labels.py samples/test_a.mp4 samples/test_b.mp4 --source-language ja --target-language en --model small --compute-type int8 --demucs-device cpu --overwrite
```

Use the improved speaker embedding backend:

```bash
.venv-dub/bin/python tools/03_dub_speaker_labels.py samples/test_a.mp4 samples/test_b.mp4 --source-language ja --target-language en --model small --compute-type int8 --demucs-device cpu --speaker-method speechbrain --num-speakers 2 --overwrite
```

Try known speaker counts when the automatic cluster estimate is poor:

```bash
--num-speakers 2
```

Assign different stock Edge voices to buckets:

```bash
--speaker-voices en-US-AnaNeural,en-US-GuyNeural,en-US-JennyNeural
```

Outputs are written under `workspace/dub-speakers/`. Useful review files:

- `speaker_map.json`
- `speaker_review.tsv`
- `speakers/SPEAKER_00/reference.wav`
- `*.speaker.ja.srt`
- `*.speaker.en.srt`
- final `*.speaker-preserve-mix.mp4`

Next experimental step: `tools/README-04-dub-voice-cloning.md`.
