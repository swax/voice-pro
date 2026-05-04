# 04 Voice Cloning

`tools/04_dub_voice_cloning.py` is the first cloned-voice renderer in the
numbered dubbing ladder. It consumes reviewed `speaker_map.json` files from
stage 03, synthesizes each translated turn with the corresponding speaker's
reference audio, mixes the generated speech with the Demucs `no_vocals` stem,
and replaces the video's audio.

The current backend is F5-TTS. It is heavier than the earlier stages and may
download model weights on the first run.

## Setup

```bash
.venv-dub/bin/python -m pip install -r requirements-04-dub-voice-cloning.txt
```

This installs the earlier speaker-label stack plus the first F5-TTS cloning
backend. F5-TTS model weights are downloaded separately by the first run unless
they are already cached.

## Run

```bash
.venv-dub/bin/python tools/04_dub_voice_cloning.py workspace/dub-speakers/test_a/speaker_map.json workspace/dub-speakers/test_b/speaker_map.json --video-dir samples --overwrite
```

For a quick smoke test, synthesize only the first few events:

```bash
.venv-dub/bin/python tools/04_dub_voice_cloning.py workspace/dub-speakers/test_a/speaker_map.json --video-dir samples --max-events 2 --overwrite
```

Outputs are written under `workspace/dub-clone/`.
