#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from dub_utils import (
    DubConfig,
    extract_source_audio,
    ffprobe_duration_ms,
    mix_dub_with_background,
    prepare_asr_audio,
    replace_video_audio,
    require_binary,
    require_demucs,
    resolve_demucs_repo,
    separate_vocals,
    synthesize_timed_audio,
    transcribe,
    translate_events,
    write_srt,
)


def process_video(video_path: Path, config: DubConfig) -> Path:
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    sample_name = video_path.stem
    work_dir = config.output_dir / sample_name
    output_video = work_dir / f"{sample_name}.english-preserve-mix.mp4"
    if output_video.exists() and not config.overwrite:
        print(f"Skipping existing output: {output_video}", flush=True)
        return output_video

    if work_dir.exists() and config.overwrite:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {video_path} ===", flush=True)
    total_ms = ffprobe_duration_ms(video_path)

    source_audio = work_dir / f"{sample_name}.source.wav"
    extract_source_audio(video_path, source_audio)

    background_stem, vocal_stem = separate_vocals(source_audio, work_dir, config)
    asr_audio = work_dir / f"{sample_name}.vocals.asr.wav"
    prepare_asr_audio(vocal_stem, asr_audio)

    source_events = transcribe(asr_audio, config)
    if not source_events:
        raise RuntimeError(f"No speech was transcribed from {video_path}")

    source_srt = work_dir / f"{sample_name}.{config.source_language}.srt"
    write_srt(source_events, source_srt)

    translated_events = translate_events(source_events, config.source_language, config.target_language)
    target_srt = work_dir / f"{sample_name}.{config.target_language}.srt"
    write_srt(translated_events, target_srt)

    tts_audio = synthesize_timed_audio(translated_events, total_ms, sample_name, work_dir, config)
    mixed_audio = work_dir / f"{sample_name}.english-preserve-mix.wav"
    mix_dub_with_background(tts_audio, background_stem, mixed_audio, total_ms, config)

    replace_video_audio(video_path, mixed_audio, output_video)
    print(f"Done: {output_video}", flush=True)
    return output_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Japanese-to-English dubber that preserves non-vocal background audio."
    )
    parser.add_argument("videos", nargs="+", type=Path, help="Input videos to dub.")
    parser.add_argument("--model", default="small", help="faster-whisper model name.")
    parser.add_argument("--source-language", default="ja", help="Whisper/translator source language code.")
    parser.add_argument("--target-language", default="en", help="Translator target language code.")
    parser.add_argument("--voice", default="en-US-AnaNeural", help="Edge-TTS voice name.")
    parser.add_argument("--compute-type", default="int8", help="faster-whisper compute type.")
    parser.add_argument("--output-dir", default=Path("workspace/dub-full"), type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--demucs-model", default="htdemucs", help="Demucs model name.")
    parser.add_argument(
        "--demucs-repo",
        default="auto",
        help="'auto' uses model/demucs when local .th weights exist; 'remote' lets Demucs download/cache models.",
    )
    parser.add_argument("--demucs-device", help="Demucs device override, for example cpu or cuda.")
    parser.add_argument("--demucs-shifts", default=1, type=int, help="Demucs random shifts.")
    parser.add_argument("--demucs-segment", type=int, help="Demucs segment length in seconds.")
    parser.add_argument("--demucs-jobs", default=0, type=int, help="Demucs worker jobs.")
    parser.add_argument("--tts-rate", default=0, type=int, help="Edge-TTS rate percent.")
    parser.add_argument("--tts-volume", default=0, type=int, help="Edge-TTS volume percent.")
    parser.add_argument("--tts-pitch", default=0, type=int, help="Edge-TTS pitch in Hz.")
    parser.add_argument("--voice-gain", default=0.0, type=float, help="Dub voice gain in dB before mixing.")
    parser.add_argument(
        "--background-gain",
        default=0.0,
        type=float,
        help="Demucs no_vocals gain in dB before mixing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    require_binary("ffmpeg")
    require_binary("ffprobe")
    require_demucs()

    config = DubConfig(
        model=args.model,
        source_language=args.source_language,
        target_language=args.target_language,
        voice=args.voice,
        compute_type=args.compute_type,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        demucs_model=args.demucs_model,
        demucs_repo=resolve_demucs_repo(args.demucs_repo),
        demucs_device=args.demucs_device,
        demucs_shifts=args.demucs_shifts,
        demucs_segment=args.demucs_segment,
        demucs_jobs=args.demucs_jobs,
        tts_rate=args.tts_rate,
        tts_volume=args.tts_volume,
        tts_pitch=args.tts_pitch,
        voice_gain=args.voice_gain,
        background_gain=args.background_gain,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    outputs = [process_video(video, config) for video in args.videos]

    print("\nOutputs:")
    for output in outputs:
        print(f"  {output}")
    print(f"Elapsed: {(time.time() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
