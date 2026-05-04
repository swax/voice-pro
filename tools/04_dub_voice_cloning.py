#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pysubs2
from pydub import AudioSegment

from dub_utils import (
    REPO_ROOT,
    ffprobe_duration_ms,
    fit_segment_to_window,
    mix_dub_with_background,
    normalize_subtitle_text,
    replace_video_audio,
    require_binary,
    write_srt,
)


@dataclass
class CloneConfig:
    backend: str
    output_dir: Path
    video_dir: Path
    video: Path | None
    overwrite: bool
    model_choice: str
    speed: float
    nfe_step: int
    cross_fade_duration: float
    reference_padding_ms: int
    max_reference_seconds: float
    voice_gain: float
    background_gain: float
    max_events: int | None


@dataclass
class SpeakerReference:
    speaker: str
    audio_path: Path
    text: str


@dataclass
class CloneTurn:
    index: int
    start: int
    end: int
    speaker: str
    source_text: str
    target_text: str


def load_speaker_map(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_path(raw_path: str | None, map_dir: Path) -> Path | None:
    if not raw_path:
        return None

    path = Path(raw_path).expanduser()
    candidates = [path] if path.is_absolute() else [REPO_ROOT / path, map_dir / path, path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def find_background_stem(map_dir: Path) -> Path:
    stems = sorted(map_dir.glob("demucs/**/no_vocals.wav"))
    if not stems:
        raise FileNotFoundError(
            f"No Demucs background stem found under {map_dir}. "
            "Run 03_dub_speaker_labels.py first."
        )
    return stems[0]


def find_vocal_reference_source(map_dir: Path, sample_name: str) -> Path | None:
    candidates = [
        map_dir / f"{sample_name}.vocals.asr.wav",
        *sorted(map_dir.glob("demucs/**/vocals.wav")),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def resolve_video(sample_name: str, config: CloneConfig, map_count: int) -> Path:
    if config.video is not None:
        if map_count != 1:
            raise SystemExit("--video can only be used with one speaker_map.json input.")
        if not config.video.exists():
            raise FileNotFoundError(config.video)
        return config.video

    for suffix in (".mp4", ".mov", ".mkv", ".webm"):
        candidate = config.video_dir / f"{sample_name}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find source video for sample {sample_name!r} in {config.video_dir}. "
        "Pass --video for one map, or --video-dir for batch runs."
    )


def load_turns(payload: dict[str, Any], max_events: int | None) -> list[CloneTurn]:
    turns = [
        CloneTurn(
            index=int(item["index"]),
            start=int(item["start_ms"]),
            end=int(item["end_ms"]),
            speaker=str(item["speaker"]),
            source_text=str(item.get("source_text", "")).strip(),
            target_text=str(item.get("target_text", "")).strip(),
        )
        for item in payload.get("turns", [])
    ]
    turns.sort(key=lambda item: (item.start, item.index))
    if max_events is not None:
        turns = turns[: max(0, max_events)]
    return turns


def speaker_event_order(payload: dict[str, Any]) -> dict[str, list[int]]:
    order: dict[str, list[int]] = {}
    for speaker in payload.get("speakers", []):
        order[str(speaker["speaker"])] = [int(item) for item in speaker.get("events", [])]
    return order


def crop_turn_audio(vocal_audio: AudioSegment, turn: CloneTurn, padding_ms: int) -> AudioSegment:
    start = max(0, turn.start - padding_ms)
    end = min(len(vocal_audio), turn.end + padding_ms)
    return vocal_audio[start:end]


def build_reference_assets(
    payload: dict[str, Any],
    map_dir: Path,
    output_dir: Path,
    turns: list[CloneTurn],
    config: CloneConfig,
) -> dict[str, SpeakerReference]:
    sample_name = str(payload["sample"])
    references_dir = output_dir / "clone-references"
    references_dir.mkdir(parents=True, exist_ok=True)

    speaker_turns: dict[str, list[CloneTurn]] = {}
    for turn in turns:
        speaker_turns.setdefault(turn.speaker, []).append(turn)

    vocal_source = find_vocal_reference_source(map_dir, sample_name)
    max_reference_ms = int(config.max_reference_seconds * 1000)
    references: dict[str, SpeakerReference] = {}

    if vocal_source is not None:
        vocal_audio = AudioSegment.from_file(vocal_source).set_channels(1).set_frame_rate(16000)
        silence = AudioSegment.silent(duration=250, frame_rate=16000)
        for speaker, speaker_specific_turns in sorted(speaker_turns.items()):
            selected_turns = sorted(
                speaker_specific_turns,
                key=lambda item: item.end - item.start,
                reverse=True,
            )
            reference_audio = AudioSegment.empty()
            reference_text: list[str] = []
            for turn in selected_turns:
                if len(reference_audio) >= max_reference_ms:
                    break
                clip = crop_turn_audio(vocal_audio, turn, config.reference_padding_ms)
                if len(clip) <= 100:
                    continue
                reference_audio += clip + silence
                reference_text.append(turn.source_text)

            if len(reference_audio) == 0:
                reference_audio = AudioSegment.silent(duration=1000, frame_rate=16000)
            audio_path = references_dir / f"{speaker}.reference.wav"
            reference_audio[:max_reference_ms].export(audio_path, format="wav")
            references[speaker] = SpeakerReference(
                speaker=speaker,
                audio_path=audio_path,
                text=normalize_subtitle_text(" ".join(reference_text)),
            )
        return references

    event_order = speaker_event_order(payload)
    turns_by_index = {turn.index: turn for turn in turns}
    for speaker in sorted(speaker_turns):
        speaker_info = next(
            (item for item in payload.get("speakers", []) if str(item.get("speaker")) == speaker),
            {},
        )
        audio_path = resolve_path(str(speaker_info.get("reference_audio", "")), map_dir)
        if audio_path is None or not audio_path.exists():
            raise FileNotFoundError(f"No reference audio found for {speaker}.")

        ordered_turns = [turns_by_index[index] for index in event_order.get(speaker, []) if index in turns_by_index]
        if not ordered_turns:
            ordered_turns = speaker_turns[speaker]
        references[speaker] = SpeakerReference(
            speaker=speaker,
            audio_path=audio_path,
            text=normalize_subtitle_text(" ".join(turn.source_text for turn in ordered_turns)),
        )
    return references


class F5Backend:
    def __init__(self, config: CloneConfig):
        self.config = config
        mpl_config_dir = REPO_ROOT / "workspace" / ".matplotlib"
        mpl_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))

        try:
            import soundfile as sf
            from cached_path import cached_path
            from f5_tts.infer.utils_infer import (
                infer_process,
                load_model,
                load_vocoder,
                preprocess_ref_audio_text,
            )
            from f5_tts.model import DiT, UNetT
        except ImportError as exc:
            raise SystemExit(
                f"Missing F5-TTS dependency: {exc.name}. "
                "Install cloning deps with "
                "`.venv-dub/bin/python -m pip install -r requirements-04-dub-voice-cloning.txt`."
            ) from exc

        self.sf = sf
        self.cached_path = cached_path
        self.infer_process = infer_process
        self.load_model = load_model
        self.preprocess_ref_audio_text = preprocess_ref_audio_text
        self.DiT = DiT
        self.UNetT = UNetT
        self.vocoder = load_vocoder()
        self.model = self.load_selected_model(config.model_choice)

    def load_selected_model(self, model_choice: str):
        if model_choice == "SWivid/E2-TTS":
            ckpt_path = str(self.cached_path("hf://SWivid/E2-TTS/E2TTS_Base/model_1200000.safetensors"))
            model_cfg = dict(
                dim=1024,
                depth=24,
                heads=16,
                ff_mult=4,
                text_mask_padding=False,
                pe_attn_head=1,
            )
            return self.load_model(self.UNetT, model_cfg, ckpt_path)

        model_config_path = REPO_ROOT / "app" / "abus_tts_f5_models.json"
        model_configs = json.loads(model_config_path.read_text(encoding="utf-8"))
        if model_choice not in model_configs:
            available = ", ".join(sorted([*model_configs, "SWivid/E2-TTS"]))
            raise SystemExit(f"Unknown F5 model {model_choice!r}. Available: {available}")

        default_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
        model_config = model_configs[model_choice]
        vocab_path = str(self.cached_path(model_config["vocab_path"])) if model_config.get("vocab_path") else ""
        ckpt_path = str(self.cached_path(model_config["model_path"]))
        model_cfg = model_config.get("config", default_cfg)
        return self.load_model(self.DiT, model_cfg, ckpt_path, vocab_file=vocab_path)

    def prepare_reference(self, reference: SpeakerReference) -> SpeakerReference:
        ref_audio, ref_text = self.preprocess_ref_audio_text(str(reference.audio_path), reference.text)
        return SpeakerReference(reference.speaker, Path(ref_audio), ref_text)

    def synthesize(self, text: str, reference: SpeakerReference, output_path: Path) -> None:
        final_wave, final_sample_rate, _ = self.infer_process(
            str(reference.audio_path),
            reference.text,
            text,
            self.model,
            self.vocoder,
            cross_fade_duration=self.config.cross_fade_duration,
            nfe_step=self.config.nfe_step,
            speed=self.config.speed,
        )
        self.sf.write(output_path, final_wave, final_sample_rate)


def make_backend(config: CloneConfig) -> F5Backend:
    if config.backend == "f5":
        return F5Backend(config)
    raise SystemExit(f"Unsupported backend: {config.backend}")


def write_clone_srt(turns: list[CloneTurn], output_path: Path) -> None:
    events = [
        pysubs2.SSAEvent(
            start=turn.start,
            end=turn.end,
            text=f"[{turn.speaker}] {turn.target_text}",
        )
        for turn in turns
    ]
    write_srt(events, output_path)


def synthesize_cloned_timeline(
    turns: list[CloneTurn],
    references: dict[str, SpeakerReference],
    total_ms: int,
    sample_name: str,
    work_dir: Path,
    backend: F5Backend,
) -> Path:
    timeline_ms = max(total_ms, turns[-1].end if turns else 0) + 1000
    timeline = AudioSegment.silent(duration=timeline_ms, frame_rate=48000).set_channels(2)
    segments_dir = work_dir / "clone-segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    print("Preparing cloned speaker references...", flush=True)
    prepared_references = {
        speaker: backend.prepare_reference(reference) for speaker, reference in sorted(references.items())
    }
    for speaker, reference in prepared_references.items():
        print(
            f"  {speaker}: ref={reference.audio_path}, text_chars={len(reference.text)}",
            flush=True,
        )

    print("Synthesizing cloned English speech per speaker bucket...", flush=True)
    for position, turn in enumerate(turns):
        text = normalize_subtitle_text(turn.target_text)
        if not text:
            continue

        raw_path = segments_dir / f"{turn.index:04d}.{turn.speaker}.f5.wav"
        backend.synthesize(text, prepared_references[turn.speaker], raw_path)
        audio = AudioSegment.from_file(raw_path).set_frame_rate(48000).set_channels(2)

        next_start = turns[position + 1].start if position + 1 < len(turns) else total_ms
        max_ms = max(250, next_start - turn.start - 50)
        audio = fit_segment_to_window(audio, max_ms)
        timeline = timeline.overlay(audio, position=turn.start)
        print(
            f"  {turn.index:02}: {turn.speaker}, start={turn.start / 1000:.2f}s, "
            f"spoken={len(audio) / 1000:.2f}s, text={text}",
            flush=True,
        )

    cloned_audio = work_dir / f"{sample_name}.clone-tts.wav"
    timeline[: total_ms + 500].export(cloned_audio, format="wav")
    return cloned_audio


def process_speaker_map(
    map_path: Path,
    config: CloneConfig,
    map_count: int,
    backend: F5Backend,
) -> Path:
    payload = load_speaker_map(map_path)
    sample_name = str(payload["sample"])
    source_video = resolve_video(sample_name, config, map_count)

    work_dir = config.output_dir / sample_name
    output_video = work_dir / f"{sample_name}.clone-preserve-mix.mp4"
    if output_video.exists() and not config.overwrite:
        print(f"Skipping existing output: {output_video}", flush=True)
        return output_video

    if work_dir.exists() and config.overwrite:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {map_path} ===", flush=True)
    print(f"Source video: {source_video}", flush=True)
    total_ms = ffprobe_duration_ms(source_video)
    turns = load_turns(payload, config.max_events)
    if not turns:
        raise RuntimeError(f"No turns found in {map_path}")

    background_stem = find_background_stem(map_path.parent)
    references = build_reference_assets(payload, map_path.parent, work_dir, turns, config)
    write_clone_srt(turns, work_dir / f"{sample_name}.clone.en.srt")

    cloned_audio = synthesize_cloned_timeline(turns, references, total_ms, sample_name, work_dir, backend)
    mixed_audio = work_dir / f"{sample_name}.clone-preserve-mix.wav"
    mix_dub_with_background(cloned_audio, background_stem, mixed_audio, total_ms, config)

    replace_video_audio(source_video, mixed_audio, output_video)
    manifest = {
        "sample": sample_name,
        "backend": config.backend,
        "model_choice": config.model_choice,
        "speed": config.speed,
        "nfe_step": config.nfe_step,
        "max_events": config.max_events,
        "source_map": str(map_path),
        "source_video": str(source_video),
        "background_stem": str(background_stem),
        "turns": len(turns),
        "output_video": str(output_video),
    }
    (work_dir / "clone_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Done: {output_video}", flush=True)
    return output_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clone speaker voices from 03_dub_speaker_labels.py artifacts and preserve ambience."
    )
    parser.add_argument("speaker_maps", nargs="+", type=Path, help="speaker_map.json files from stage 03.")
    parser.add_argument("--backend", choices=["f5"], default="f5", help="Voice-cloning backend.")
    parser.add_argument("--video-dir", default=Path("samples"), type=Path, help="Directory containing source videos.")
    parser.add_argument("--video", type=Path, help="Explicit source video for a single speaker map.")
    parser.add_argument("--output-dir", default=Path("workspace/dub-clone"), type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--model-choice", default="SWivid/F5-TTS_v1", help="F5-TTS model choice.")
    parser.add_argument("--speed", default=1.0, type=float, help="F5-TTS speech speed.")
    parser.add_argument("--nfe-step", default=32, type=int, help="F5-TTS denoising steps.")
    parser.add_argument("--cross-fade-duration", default=0.15, type=float)
    parser.add_argument("--reference-padding-ms", default=80, type=int)
    parser.add_argument("--max-reference-seconds", default=15.0, type=float)
    parser.add_argument("--voice-gain", default=0.0, type=float, help="Cloned voice gain in dB before mixing.")
    parser.add_argument("--background-gain", default=0.0, type=float, help="no_vocals gain in dB before mixing.")
    parser.add_argument("--max-events", type=int, help="Debug limit for quick cloning smoke tests.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_binary("ffmpeg")
    require_binary("ffprobe")

    config = CloneConfig(
        backend=args.backend,
        output_dir=args.output_dir,
        video_dir=args.video_dir,
        video=args.video,
        overwrite=args.overwrite,
        model_choice=args.model_choice,
        speed=args.speed,
        nfe_step=args.nfe_step,
        cross_fade_duration=args.cross_fade_duration,
        reference_padding_ms=args.reference_padding_ms,
        max_reference_seconds=args.max_reference_seconds,
        voice_gain=args.voice_gain,
        background_gain=args.background_gain,
        max_events=args.max_events,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    backend = make_backend(config)
    outputs = [
        process_speaker_map(map_path, config, len(args.speaker_maps), backend)
        for map_path in args.speaker_maps
    ]

    print("\nOutputs:")
    for output in outputs:
        print(f"  {output}")
    print(f"Elapsed: {(time.time() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
