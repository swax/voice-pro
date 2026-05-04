#!/usr/bin/env python3
import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import edge_tts
import pysubs2
from deep_translator import GoogleTranslator
from faster_whisper import WhisperModel
from pydub import AudioSegment


@dataclass
class DubConfig:
    model: str
    source_language: str
    target_language: str
    voice: str
    compute_type: str
    output_dir: Path
    overwrite: bool


def run(cmd: list[str]) -> None:
    print("+", " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, check=True)


def require_binary(name: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(f"Missing required executable: {name}")


def ms_to_srt_time(ms: int) -> str:
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


def write_srt(events: list[pysubs2.SSAEvent], path: Path) -> None:
    lines: list[str] = []
    for index, event in enumerate(events, start=1):
        lines.append(str(index))
        lines.append(f"{ms_to_srt_time(event.start)} --> {ms_to_srt_time(event.end)}")
        lines.append(event.plaintext.strip())
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def normalize_subtitle_text(text: str) -> str:
    return " ".join(text.replace("\n", " ").split()).strip()


def transcribe(input_audio: Path, config: DubConfig) -> list[pysubs2.SSAEvent]:
    print(f"Loading faster-whisper model {config.model!r}...", flush=True)
    model = WhisperModel(
        config.model,
        device="cpu",
        compute_type=config.compute_type,
        download_root=str(config.output_dir / "models"),
    )

    print(f"Transcribing {input_audio.name} as {config.source_language}...", flush=True)
    segments, info = model.transcribe(
        str(input_audio),
        language=config.source_language,
        task="transcribe",
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
    )

    events: list[pysubs2.SSAEvent] = []
    for segment in segments:
        text = normalize_subtitle_text(segment.text)
        if not text:
            continue
        events.append(
            pysubs2.SSAEvent(
                start=max(0, int(segment.start * 1000)),
                end=max(0, int(segment.end * 1000)),
                text=text,
            )
        )
        print(f"  [{segment.start:6.2f}-{segment.end:6.2f}] {text}", flush=True)

    print(
        f"Detected language={info.language}, probability={info.language_probability:.2f}; "
        f"segments={len(events)}",
        flush=True,
    )
    return events


def translate_events(
    events: list[pysubs2.SSAEvent], source_language: str, target_language: str
) -> list[pysubs2.SSAEvent]:
    translator = GoogleTranslator(source=source_language, target=target_language)
    translated: list[pysubs2.SSAEvent] = []

    print(f"Translating {len(events)} subtitle events to {target_language}...", flush=True)
    for index, event in enumerate(events, start=1):
        source_text = event.plaintext.strip()
        try:
            target_text = translator.translate(source_text)
        except Exception as exc:
            print(f"  translation failed for event {index}: {exc}; keeping source text", flush=True)
            target_text = source_text
        target_text = normalize_subtitle_text(target_text)
        translated.append(pysubs2.SSAEvent(start=event.start, end=event.end, text=target_text))
        print(f"  {index:02}: {target_text}", flush=True)

    return translated


async def edge_tts_save(text: str, voice: str, output_path: Path, rate: int = 0) -> None:
    rate_option = f"+{rate}%" if rate >= 0 else f"{rate}%"
    communicate = edge_tts.Communicate(text, voice, rate=rate_option)
    await communicate.save(str(output_path))


def fit_segment_to_window(segment: AudioSegment, max_ms: int) -> AudioSegment:
    if max_ms <= 250 or len(segment) <= max_ms:
        return segment
    if len(segment) <= max_ms + 500:
        return segment[:max_ms]

    speed = min(1.8, len(segment) / max_ms)
    if speed < 1.1:
        return segment[:max_ms]

    faster = segment.speedup(playback_speed=speed, chunk_size=80, crossfade=20)
    return faster[:max_ms] if len(faster) > max_ms else faster


def synthesize_timed_audio(
    events: list[pysubs2.SSAEvent],
    source_video: Path,
    work_dir: Path,
    config: DubConfig,
) -> Path:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(source_video),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    total_ms = int(float(probe.stdout.strip()) * 1000)
    timeline = AudioSegment.silent(duration=max(total_ms, events[-1].end if events else 0) + 1000)
    segments_dir = work_dir / "tts-segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    print(f"Synthesizing English speech with {config.voice}...", flush=True)
    for index, event in enumerate(events, start=1):
        text = event.plaintext.strip()
        if not text:
            continue

        raw_path = segments_dir / f"{index:04d}.mp3"
        asyncio.run(edge_tts_save(text, config.voice, raw_path))
        audio = AudioSegment.from_file(raw_path)

        next_start = events[index].start if index < len(events) else total_ms
        max_ms = max(250, next_start - event.start - 50)
        audio = fit_segment_to_window(audio, max_ms)
        timeline = timeline.overlay(audio, position=event.start)
        print(
            f"  {index:02}: start={event.start / 1000:.2f}s, "
            f"spoken={len(audio) / 1000:.2f}s, text={text}",
            flush=True,
        )

    dubbed_audio = work_dir / f"{source_video.stem}.english-dub.mp3"
    timeline[: total_ms + 500].export(dubbed_audio, format="mp3")
    return dubbed_audio


def process_video(video_path: Path, config: DubConfig) -> Path:
    sample_name = video_path.stem
    work_dir = config.output_dir / sample_name
    if work_dir.exists() and config.overwrite:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {video_path} ===", flush=True)
    extracted_audio = work_dir / f"{sample_name}.wav"
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(extracted_audio),
        ]
    )

    source_events = transcribe(extracted_audio, config)
    if not source_events:
        raise RuntimeError(f"No speech was transcribed from {video_path}")

    source_srt = work_dir / f"{sample_name}.ja.srt"
    write_srt(source_events, source_srt)

    translated_events = translate_events(source_events, config.source_language, config.target_language)
    english_srt = work_dir / f"{sample_name}.en.srt"
    write_srt(translated_events, english_srt)

    dubbed_audio = synthesize_timed_audio(translated_events, video_path, work_dir, config)
    output_video = work_dir / f"{sample_name}.english-dub.mp4"
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(dubbed_audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_video),
        ]
    )

    print(f"Done: {output_video}", flush=True)
    return output_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lean Japanese-to-English sample video dubber.")
    parser.add_argument("videos", nargs="+", type=Path, help="Input videos to dub.")
    parser.add_argument("--model", default="small", help="faster-whisper model name.")
    parser.add_argument("--source-language", default="ja", help="Whisper/translator source language code.")
    parser.add_argument("--target-language", default="en", help="Translator target language code.")
    parser.add_argument("--voice", default="en-US-AnaNeural", help="Edge-TTS voice name.")
    parser.add_argument("--compute-type", default="int8", help="faster-whisper compute type.")
    parser.add_argument("--output-dir", default=Path("workspace/lean-dub"), type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    require_binary("ffmpeg")
    require_binary("ffprobe")
    args = parse_args()
    config = DubConfig(
        model=args.model,
        source_language=args.source_language,
        target_language=args.target_language,
        voice=args.voice,
        compute_type=args.compute_type,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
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
