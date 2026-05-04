from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import edge_tts
    import pysubs2
    from deep_translator import GoogleTranslator
    from faster_whisper import WhisperModel
    from pydub import AudioSegment
except ImportError as exc:
    raise SystemExit(
        f"Missing Python dependency: {exc.name}. "
        "Install the dubbing dependencies first."
    ) from exc


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class DubConfig:
    model: str
    source_language: str
    target_language: str
    voice: str
    compute_type: str
    output_dir: Path
    overwrite: bool
    demucs_model: str
    demucs_repo: Path | None
    demucs_device: str | None
    demucs_shifts: int
    demucs_segment: int | None
    demucs_jobs: int
    tts_rate: int
    tts_volume: int
    tts_pitch: int
    voice_gain: float
    background_gain: float


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def capture(cmd: list[str]) -> str:
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    return result.stdout.strip()


def require_binary(name: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(f"Missing required executable: {name}")


def demucs_env() -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    current = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{current}" if current else src_path
    return env


def require_demucs() -> None:
    probe = subprocess.run(
        [sys.executable, "-c", "import demucs.separate"],
        text=True,
        capture_output=True,
        env=demucs_env(),
    )
    if probe.returncode == 0:
        return

    stderr = probe.stderr.strip()
    detail = f"\n\nImport error:\n{stderr}" if stderr else ""
    raise SystemExit(
        "Demucs is required for the preserve/mix path. "
        "Install it with `python -m pip install -r requirements-02-dub-ambient.txt` "
        "or use the full Voice-Pro environment."
        f"{detail}"
    )


def resolve_demucs_repo(raw_repo: str) -> Path | None:
    if raw_repo.lower() in {"", "none", "remote"}:
        return None
    if raw_repo.lower() == "auto":
        local_repo = REPO_ROOT / "model" / "demucs"
        if any(local_repo.glob("*.th")):
            return local_repo
        print(
            "No local Demucs .th weights found in model/demucs; "
            "letting Demucs use its default remote model cache.",
            flush=True,
        )
        return None

    repo = Path(raw_repo).expanduser()
    if not repo.is_absolute():
        repo = REPO_ROOT / repo
    return repo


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


def ffprobe_duration_ms(media_path: Path) -> int:
    stdout = capture(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
    )
    return int(float(stdout) * 1000)


def extract_source_audio(video_path: Path, output_path: Path) -> Path:
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(output_path),
        ]
    )
    return output_path


def prepare_asr_audio(input_audio: Path, output_path: Path) -> Path:
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_audio),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(output_path),
        ]
    )
    return output_path


def separate_vocals(source_audio: Path, work_dir: Path, config: DubConfig) -> tuple[Path, Path]:
    demucs_root = work_dir / "demucs"
    cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "-n",
        config.demucs_model,
        "--two-stems",
        "vocals",
        "--float32",
        "-o",
        str(demucs_root),
        str(source_audio),
    ]
    if config.demucs_repo is not None:
        cmd.extend(["--repo", str(config.demucs_repo)])
    if config.demucs_device:
        cmd.extend(["--device", config.demucs_device])
    if config.demucs_shifts != 1:
        cmd.extend(["--shifts", str(config.demucs_shifts)])
    if config.demucs_segment is not None:
        cmd.extend(["--segment", str(config.demucs_segment)])
    if config.demucs_jobs:
        cmd.extend(["--jobs", str(config.demucs_jobs)])

    run(cmd, env=demucs_env())

    stem_dir = demucs_root / config.demucs_model / source_audio.stem
    background_stem = stem_dir / "no_vocals.wav"
    vocal_stem = stem_dir / "vocals.wav"
    if not background_stem.exists() or not vocal_stem.exists():
        raise RuntimeError(
            "Demucs completed, but the expected stems were not found: "
            f"{background_stem} and {vocal_stem}"
        )
    return background_stem, vocal_stem


def transcribe(input_audio: Path, config: DubConfig) -> list[pysubs2.SSAEvent]:
    print(f"Loading faster-whisper model {config.model!r}...", flush=True)
    model = WhisperModel(
        config.model,
        device="cpu",
        compute_type=config.compute_type,
        download_root=str(config.output_dir / "models"),
    )

    print(f"Transcribing vocal stem as {config.source_language}...", flush=True)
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


async def edge_tts_save(
    text: str,
    voice: str,
    output_path: Path,
    rate: int = 0,
    volume: int = 0,
    pitch: int = 0,
) -> None:
    rate_option = f"+{rate}%" if rate >= 0 else f"{rate}%"
    volume_option = f"+{volume}%" if volume >= 0 else f"{volume}%"
    pitch_option = f"+{pitch}Hz" if pitch >= 0 else f"{pitch}Hz"
    communicate = edge_tts.Communicate(
        text,
        voice,
        rate=rate_option,
        volume=volume_option,
        pitch=pitch_option,
    )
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
    total_ms: int,
    sample_name: str,
    work_dir: Path,
    config: DubConfig,
) -> Path:
    timeline_ms = max(total_ms, events[-1].end if events else 0) + 1000
    timeline = AudioSegment.silent(duration=timeline_ms, frame_rate=48000).set_channels(2)
    segments_dir = work_dir / "tts-segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    print(f"Synthesizing English speech with {config.voice}...", flush=True)
    for index, event in enumerate(events, start=1):
        text = event.plaintext.strip()
        if not text:
            continue

        raw_path = segments_dir / f"{index:04d}.mp3"
        asyncio.run(
            edge_tts_save(
                text,
                config.voice,
                raw_path,
                rate=config.tts_rate,
                volume=config.tts_volume,
                pitch=config.tts_pitch,
            )
        )
        audio = AudioSegment.from_file(raw_path).set_frame_rate(48000).set_channels(2)

        next_start = events[index].start if index < len(events) else total_ms
        max_ms = max(250, next_start - event.start - 50)
        audio = fit_segment_to_window(audio, max_ms)
        timeline = timeline.overlay(audio, position=event.start)
        print(
            f"  {index:02}: start={event.start / 1000:.2f}s, "
            f"spoken={len(audio) / 1000:.2f}s, text={text}",
            flush=True,
        )

    dubbed_audio = work_dir / f"{sample_name}.english-tts.wav"
    timeline[: total_ms + 500].export(dubbed_audio, format="wav")
    return dubbed_audio


def mix_dub_with_background(
    tts_audio: Path,
    background_audio: Path,
    output_path: Path,
    duration_ms: int,
    config: DubConfig,
) -> Path:
    filter_complex = (
        f"[0:a]volume={config.voice_gain}dB[a0];"
        f"[1:a]volume={config.background_gain}dB[a1];"
        "[a0][a1]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[a]"
    )
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(tts_audio),
            "-i",
            str(background_audio),
            "-filter_complex",
            filter_complex,
            "-map",
            "[a]",
            "-t",
            f"{duration_ms / 1000:.3f}",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(output_path),
        ]
    )
    return output_path


def replace_video_audio(video_path: Path, audio_path: Path, output_path: Path) -> Path:
    audio_codec = "libopus" if output_path.suffix.lower() == ".webm" else "aac"
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            audio_codec,
            "-shortest",
            str(output_path),
        ]
    )
    return output_path
