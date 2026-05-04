# 04 Voice Cloning

`tools/04_dub_voice_cloning.py` is a placeholder for the cloned-voice renderer.
It is intentionally not wired yet.

The intended input is a reviewed `speaker_map.json` from
`tools/03_dub_speaker_labels.py`, plus the extracted speaker reference clips
under `speakers/SPEAKER_*`. Once the speaker labels are reliable enough, this
stage should swap the stock Edge-TTS renderer for a cloning backend such as
F5-TTS, CosyVoice, or another local voice-cloning model, then reuse the same
Demucs `no_vocals` mixing and video muxing helpers from `tools/dub_utils.py`.

## Setup

```bash
.venv-dub/bin/python -m pip install -r requirements-04-dub-voice-cloning.txt
```

This currently installs the speaker-label stack only. Add the cloning backend
requirements here after the renderer is chosen.
