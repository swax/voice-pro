#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Placeholder for cloned-voice dubbing. Run 03_dub_speaker_labels.py "
            "first to produce and validate speaker_map.json."
        )
    )
    parser.add_argument(
        "--speaker-map",
        type=Path,
        help="Path to a reviewed speaker_map.json from 03_dub_speaker_labels.py.",
    )
    return parser.parse_args()


def main() -> int:
    parse_args()
    raise SystemExit(
        "04_dub_voice_cloning.py is not implemented yet. "
        "Next step: consume reviewed speaker_map.json files and render each "
        "speaker through F5-TTS or CosyVoice reference audio."
    )


if __name__ == "__main__":
    main()
