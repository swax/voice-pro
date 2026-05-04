#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pysubs2
from pydub import AudioSegment

from dub_utils import (
    DubConfig,
    edge_tts_save,
    extract_source_audio,
    ffprobe_duration_ms,
    fit_segment_to_window,
    mix_dub_with_background,
    normalize_subtitle_text,
    prepare_asr_audio,
    replace_video_audio,
    require_binary,
    require_demucs,
    resolve_demucs_repo,
    run,
    separate_vocals,
    transcribe,
    translate_events,
    write_srt,
)


@dataclass
class SpeakerDubConfig(DubConfig):
    speaker_method: str
    num_speakers: int | None
    min_speakers: int
    max_speakers: int
    cluster_min_score: float
    speechbrain_model: str
    speechbrain_device: str | None
    embedding_window_ms: int
    embedding_hop_ms: int
    embedding_min_ms: int
    speaker_voices: list[str]
    reference_padding_ms: int
    max_reference_seconds: float
    write_event_clips: bool
    pyannote_model: str
    hf_token: str | None


@dataclass
class SpeakerTurn:
    index: int
    start: int
    end: int
    source_text: str
    target_text: str
    speaker: str
    score: float | None = None


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return vector
    return vector / norm


def audio_samples(segment: AudioSegment) -> np.ndarray:
    segment = segment.set_channels(1).set_frame_rate(16000)
    samples = np.array(segment.get_array_of_samples()).astype(np.float32)
    if samples.size == 0:
        return np.zeros(16000, dtype=np.float32)
    samples /= float(1 << (8 * segment.sample_width - 1))
    samples -= float(samples.mean())
    peak = float(np.max(np.abs(samples)))
    if peak > 1e-5:
        samples /= peak
    return samples


def dct_basis(n_coeffs: int, n_bins: int) -> np.ndarray:
    k = np.arange(n_coeffs, dtype=np.float32)[:, None]
    n = np.arange(n_bins, dtype=np.float32)[None, :]
    return np.cos(math.pi / n_bins * (n + 0.5) * k)


def spectral_embedding(segment: AudioSegment, n_coeffs: int = 24) -> np.ndarray:
    samples = audio_samples(segment)
    frame_size = 400
    hop = 160
    if samples.size < frame_size:
        samples = np.pad(samples, (0, frame_size - samples.size))

    frame_count = 1 + max(0, (samples.size - frame_size) // hop)
    frames = np.stack(
        [samples[i * hop : i * hop + frame_size] for i in range(frame_count)],
        axis=0,
    )
    frames *= np.hanning(frame_size).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame_size, d=1 / 16000)
    keep = (freqs >= 80) & (freqs <= 7600)
    spectrum = spectrum[:, keep]
    freqs = freqs[keep]

    log_spectrum = np.log1p(spectrum)
    mean_log = log_spectrum.mean(axis=0)
    coeffs = dct_basis(n_coeffs, mean_log.size) @ mean_log

    frame_energy = np.sqrt(np.mean(frames**2, axis=1) + 1e-9)
    avg_power = spectrum.mean(axis=0) + 1e-9
    centroid = float(np.sum(freqs * avg_power) / np.sum(avg_power)) / 8000.0
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid * 8000.0) ** 2) * avg_power) / np.sum(avg_power))) / 8000.0
    rolloff_index = int(np.searchsorted(np.cumsum(avg_power), np.sum(avg_power) * 0.85))
    rolloff = float(freqs[min(rolloff_index, len(freqs) - 1)]) / 8000.0
    zcr = float(np.mean(samples[:-1] * samples[1:] < 0.0)) if samples.size > 1 else 0.0
    rms = float(np.mean(frame_energy))

    features = np.concatenate(
        [
            coeffs.astype(np.float32),
            np.array([centroid, bandwidth, rolloff, zcr, rms], dtype=np.float32),
        ]
    )
    features = np.nan_to_num(features, copy=False)
    return normalize_vector(features)


def crop_event_audio(
    vocal_audio: AudioSegment,
    event: pysubs2.SSAEvent,
    padding_ms: int,
) -> AudioSegment:
    start = max(0, event.start - padding_ms)
    end = min(len(vocal_audio), event.end + padding_ms)
    return vocal_audio[start:end]


def split_audio_windows(segment: AudioSegment, window_ms: int, hop_ms: int) -> list[AudioSegment]:
    if window_ms <= 0 or len(segment) <= window_ms:
        return [segment]

    hop_ms = max(1, hop_ms)
    windows = [segment[start : start + window_ms] for start in range(0, len(segment) - window_ms + 1, hop_ms)]
    if not windows:
        return [segment]

    last_start = len(segment) - window_ms
    if last_start > 0 and last_start - ((len(windows) - 1) * hop_ms) > hop_ms // 2:
        windows.append(segment[last_start:])
    return windows


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def stable_speaker_names(labels: np.ndarray) -> list[str]:
    label_map: dict[int, int] = {}
    names: list[str] = []
    for raw_label in labels:
        label = int(raw_label)
        if label not in label_map:
            label_map[label] = len(label_map)
        names.append(f"SPEAKER_{label_map[label]:02d}")
    return names


def centroid_scores(vectors: np.ndarray, labels: np.ndarray) -> list[float | None]:
    centroid_map: dict[int, np.ndarray] = {}
    for label in sorted(set(int(item) for item in labels)):
        members = vectors[labels == label]
        centroid_map[label] = normalize_vector(members.mean(axis=0))

    return [cosine_similarity(vector, centroid_map[int(label)]) for vector, label in zip(vectors, labels)]


def farthest_first_init(vectors: np.ndarray, k: int) -> np.ndarray:
    centroids = [vectors[0]]
    while len(centroids) < k:
        scores = np.array(
            [max(cosine_similarity(vector, centroid) for centroid in centroids) for vector in vectors]
        )
        centroids.append(vectors[int(np.argmin(scores))])
    return np.stack(centroids, axis=0)


def spherical_kmeans(vectors: np.ndarray, k: int, max_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
    if k <= 1:
        labels = np.zeros(vectors.shape[0], dtype=np.int32)
        centroid = normalize_vector(vectors.mean(axis=0))
        return labels, centroid[None, :]

    centroids = farthest_first_init(vectors, k)
    labels = np.zeros(vectors.shape[0], dtype=np.int32)
    for _ in range(max_iter):
        similarities = vectors @ centroids.T
        new_labels = np.argmax(similarities, axis=1).astype(np.int32)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cluster in range(k):
            members = vectors[labels == cluster]
            if members.size == 0:
                continue
            centroids[cluster] = normalize_vector(members.mean(axis=0))
    return labels, centroids


def silhouette_score(vectors: np.ndarray, labels: np.ndarray) -> float:
    unique_labels = sorted(set(int(label) for label in labels))
    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return -1.0

    distances = 1.0 - np.clip(vectors @ vectors.T, -1.0, 1.0)
    scores: list[float] = []
    for index, label in enumerate(labels):
        same = labels == label
        same[index] = False
        a = float(distances[index, same].mean()) if np.any(same) else 0.0
        b = min(
            float(distances[index, labels == other].mean())
            for other in unique_labels
            if other != int(label) and np.any(labels == other)
        )
        denom = max(a, b)
        scores.append(0.0 if denom <= 1e-8 else (b - a) / denom)
    return float(np.mean(scores))


def choose_speaker_clusters(vectors: np.ndarray, config: SpeakerDubConfig) -> tuple[np.ndarray, float]:
    n_events = vectors.shape[0]
    if n_events == 0:
        return np.array([], dtype=np.int32), -1.0

    if config.num_speakers is not None:
        k = max(1, min(config.num_speakers, n_events))
        labels, _ = spherical_kmeans(vectors, k)
        score = silhouette_score(vectors, labels) if k > 1 else -1.0
        return labels, score

    max_k = max(config.min_speakers, min(config.max_speakers, n_events))
    min_k = max(1, min(config.min_speakers, max_k))
    best_labels = np.zeros(n_events, dtype=np.int32)
    best_score = -1.0
    for k in range(min_k, max_k + 1):
        labels, _ = spherical_kmeans(vectors, k)
        score = silhouette_score(vectors, labels) if k > 1 else -1.0
        if score > best_score:
            best_labels = labels
            best_score = score

    if best_score < config.cluster_min_score and min_k <= 1:
        return np.zeros(n_events, dtype=np.int32), best_score
    return best_labels, best_score


def assign_speakers_by_embeddings(
    source_events: list[pysubs2.SSAEvent],
    vocal_stem: Path,
    config: SpeakerDubConfig,
) -> tuple[list[str], float, list[float | None]]:
    vocal_audio = AudioSegment.from_file(vocal_stem).set_channels(1).set_frame_rate(16000)
    embeddings: list[np.ndarray] = []
    for event in source_events:
        clip = crop_event_audio(vocal_audio, event, config.reference_padding_ms)
        embeddings.append(spectral_embedding(clip))

    vectors = np.stack(embeddings, axis=0)
    labels, score = choose_speaker_clusters(vectors, config)
    event_scores = centroid_scores(vectors, labels)
    return stable_speaker_names(labels), score, event_scores


def speechbrain_classifier(config: SpeakerDubConfig):
    try:
        import torch
        import torchaudio

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]

        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError as exc:
        raise SystemExit(
            "speechbrain is not installed. Install stage 03 requirements or use "
            "`--speaker-method embeddings`."
        ) from exc

    device = config.speechbrain_device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    savedir = config.output_dir / "models" / "speechbrain-ecapa"
    print(
        f"Loading SpeechBrain speaker embedding model {config.speechbrain_model!r} on {device}...",
        flush=True,
    )
    classifier = EncoderClassifier.from_hparams(
        source=config.speechbrain_model,
        savedir=str(savedir),
        run_opts={"device": device},
    )
    return classifier, torch


def speechbrain_embedding(
    classifier: Any,
    torch_module: Any,
    segment: AudioSegment,
    config: SpeakerDubConfig,
) -> np.ndarray:
    window_embeddings: list[np.ndarray] = []
    for window in split_audio_windows(segment, config.embedding_window_ms, config.embedding_hop_ms):
        samples = audio_samples(window)
        min_samples = int(16000 * max(0, config.embedding_min_ms) / 1000)
        if samples.size == 0:
            samples = np.zeros(max(1, min_samples), dtype=np.float32)
        elif samples.size < min_samples:
            repeats = int(math.ceil(min_samples / samples.size))
            samples = np.tile(samples, repeats)[:min_samples]

        wav = torch_module.from_numpy(samples).float().unsqueeze(0).to(classifier.device)
        with torch_module.inference_mode():
            embedding = classifier.encode_batch(wav).squeeze().detach().cpu().numpy()
        window_embeddings.append(normalize_vector(embedding))

    return normalize_vector(np.median(np.stack(window_embeddings, axis=0), axis=0))


def assign_speakers_by_speechbrain(
    source_events: list[pysubs2.SSAEvent],
    vocal_stem: Path,
    config: SpeakerDubConfig,
) -> tuple[list[str], float, list[float | None]]:
    classifier, torch_module = speechbrain_classifier(config)
    vocal_audio = AudioSegment.from_file(vocal_stem).set_channels(1).set_frame_rate(16000)

    embeddings: list[np.ndarray] = []
    for index, event in enumerate(source_events, start=1):
        clip = crop_event_audio(vocal_audio, event, config.reference_padding_ms)
        embedding = speechbrain_embedding(classifier, torch_module, clip, config)
        embeddings.append(embedding)
        print(
            f"  embedded event {index:02}: {event.start / 1000:.2f}-{event.end / 1000:.2f}s",
            flush=True,
        )

    vectors = np.stack(embeddings, axis=0)
    labels, score = choose_speaker_clusters(vectors, config)
    event_scores = centroid_scores(vectors, labels)
    return stable_speaker_names(labels), score, event_scores


def assign_speakers_by_pyannote(
    source_events: list[pysubs2.SSAEvent],
    asr_audio: Path,
    work_dir: Path,
    config: SpeakerDubConfig,
) -> tuple[list[str], float, list[float | None]]:
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise SystemExit(
            "pyannote.audio is not installed. Install it or use "
            "`--speaker-method embeddings`."
        ) from exc

    token = config.hf_token
    if not token:
        raise SystemExit(
            "pyannote diarization requires a Hugging Face token. Set HF_TOKEN "
            "or pass --hf-token, and accept the model terms on Hugging Face."
        )

    print(f"Loading pyannote diarization model {config.pyannote_model!r}...", flush=True)
    pipeline = Pipeline.from_pretrained(config.pyannote_model, token=token)
    kwargs: dict[str, int] = {}
    if config.num_speakers is not None:
        kwargs["num_speakers"] = config.num_speakers
    else:
        kwargs["min_speakers"] = config.min_speakers
        kwargs["max_speakers"] = config.max_speakers

    diarization = pipeline(str(asr_audio), **kwargs)
    rttm_path = work_dir / "speakers.rttm"
    with rttm_path.open("w", encoding="utf-8") as rttm:
        diarization.write_rttm(rttm)

    turns: list[tuple[int, int, str]] = []
    for segment, _, speaker in diarization.itertracks(yield_label=True):
        turns.append((int(segment.start * 1000), int(segment.end * 1000), str(speaker)))

    assigned: list[str] = []
    scores: list[float | None] = []
    for event in source_events:
        overlaps: dict[str, int] = {}
        for start, end, speaker in turns:
            overlap = max(0, min(event.end, end) - max(event.start, start))
            if overlap > 0:
                overlaps[speaker] = overlaps.get(speaker, 0) + overlap
        if overlaps:
            speaker, overlap_ms = max(overlaps.items(), key=lambda item: item[1])
            assigned.append(speaker)
            scores.append(overlap_ms / max(1, event.end - event.start))
        else:
            assigned.append("SPEAKER_UNKNOWN")
            scores.append(None)
    return assigned, -1.0, scores


def speaker_voice_map(speakers: list[str], voices: list[str], default_voice: str) -> dict[str, str]:
    unique = sorted(set(speakers))
    if not voices:
        voices = [default_voice]
    return {speaker: voices[index % len(voices)] for index, speaker in enumerate(unique)}


def speaker_srt_events(turns: list[SpeakerTurn], translated: bool) -> list[pysubs2.SSAEvent]:
    events: list[pysubs2.SSAEvent] = []
    for turn in turns:
        text = turn.target_text if translated else turn.source_text
        events.append(
            pysubs2.SSAEvent(
                start=turn.start,
                end=turn.end,
                text=f"[{turn.speaker}] {text}",
            )
        )
    return events


def export_speaker_artifacts(
    turns: list[SpeakerTurn],
    vocal_stem: Path,
    work_dir: Path,
    sample_name: str,
    voice_map: dict[str, str],
    cluster_score: float,
    config: SpeakerDubConfig,
) -> Path:
    speakers_dir = work_dir / "speakers"
    if speakers_dir.exists():
        shutil.rmtree(speakers_dir)
    speakers_dir.mkdir(parents=True, exist_ok=True)

    vocal_audio = AudioSegment.from_file(vocal_stem).set_channels(1).set_frame_rate(16000)
    speaker_data: dict[str, dict[str, Any]] = {}
    for turn in turns:
        speaker = turn.speaker
        speaker_dir = speakers_dir / speaker
        speaker_dir.mkdir(parents=True, exist_ok=True)
        speaker_data.setdefault(
            speaker,
            {
                "speaker": speaker,
                "voice": voice_map[speaker],
                "events": [],
                "total_ms": 0,
                "reference_audio": str(speaker_dir / "reference.wav"),
            },
        )
        speaker_data[speaker]["events"].append(turn.index)
        speaker_data[speaker]["total_ms"] += max(0, turn.end - turn.start)

        if config.write_event_clips:
            clip = crop_event_audio(vocal_audio, pysubs2.SSAEvent(start=turn.start, end=turn.end), config.reference_padding_ms)
            clip.export(speaker_dir / f"event_{turn.index:04d}.wav", format="wav")

    silence = AudioSegment.silent(duration=250, frame_rate=16000)
    max_reference_ms = int(config.max_reference_seconds * 1000)
    for speaker, data in speaker_data.items():
        selected_turns = sorted(
            [turn for turn in turns if turn.speaker == speaker],
            key=lambda item: item.end - item.start,
            reverse=True,
        )
        reference = AudioSegment.empty()
        for turn in selected_turns:
            if len(reference) >= max_reference_ms:
                break
            clip = crop_event_audio(vocal_audio, pysubs2.SSAEvent(start=turn.start, end=turn.end), config.reference_padding_ms)
            reference += clip + silence
        if len(reference) == 0:
            reference = AudioSegment.silent(duration=1000, frame_rate=16000)
        reference[:max_reference_ms].export(data["reference_audio"], format="wav")

    payload = {
        "sample": sample_name,
        "method": config.speaker_method,
        "cluster_score": cluster_score,
        "speakers": [speaker_data[key] for key in sorted(speaker_data)],
        "turns": [
            {
                "index": turn.index,
                "start_ms": turn.start,
                "end_ms": turn.end,
                "speaker": turn.speaker,
                "score": turn.score,
                "source_text": turn.source_text,
                "target_text": turn.target_text,
            }
            for turn in turns
        ],
    }
    map_path = work_dir / "speaker_map.json"
    map_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    review_lines = ["index\tstart_ms\tend_ms\tspeaker\tscore\tsource_text\ttarget_text"]
    for turn in turns:
        score = "" if turn.score is None else f"{turn.score:.4f}"
        review_lines.append(
            "\t".join(
                [
                    str(turn.index),
                    str(turn.start),
                    str(turn.end),
                    turn.speaker,
                    score,
                    normalize_subtitle_text(turn.source_text),
                    normalize_subtitle_text(turn.target_text),
                ]
            )
        )
    (work_dir / "speaker_review.tsv").write_text("\n".join(review_lines) + "\n", encoding="utf-8")
    return map_path


def synthesize_speaker_timed_audio(
    turns: list[SpeakerTurn],
    voice_map: dict[str, str],
    total_ms: int,
    sample_name: str,
    work_dir: Path,
    config: SpeakerDubConfig,
) -> Path:
    timeline_ms = max(total_ms, turns[-1].end if turns else 0) + 1000
    timeline = AudioSegment.silent(duration=timeline_ms, frame_rate=48000).set_channels(2)
    segments_dir = work_dir / "tts-segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    print("Synthesizing English speech per speaker bucket...", flush=True)
    for index, turn in enumerate(turns):
        text = normalize_subtitle_text(turn.target_text)
        if not text:
            continue

        voice = voice_map[turn.speaker]
        raw_path = segments_dir / f"{turn.index:04d}.{turn.speaker}.{voice}.mp3"
        asyncio.run(
            edge_tts_save(
                text,
                voice,
                raw_path,
                rate=config.tts_rate,
                volume=config.tts_volume,
                pitch=config.tts_pitch,
            )
        )
        audio = AudioSegment.from_file(raw_path).set_frame_rate(48000).set_channels(2)

        next_start = turns[index + 1].start if index + 1 < len(turns) else total_ms
        max_ms = max(250, next_start - turn.start - 50)
        audio = fit_segment_to_window(audio, max_ms)
        timeline = timeline.overlay(audio, position=turn.start)
        print(
            f"  {turn.index:02}: {turn.speaker} voice={voice}, "
            f"start={turn.start / 1000:.2f}s, spoken={len(audio) / 1000:.2f}s, text={text}",
            flush=True,
        )

    dubbed_audio = work_dir / f"{sample_name}.speaker-tts.wav"
    timeline[: total_ms + 500].export(dubbed_audio, format="wav")
    return dubbed_audio


def build_turns(
    source_events: list[pysubs2.SSAEvent],
    translated_events: list[pysubs2.SSAEvent],
    speakers: list[str],
    scores: list[float | None],
) -> list[SpeakerTurn]:
    turns: list[SpeakerTurn] = []
    for index, (source, target, speaker, score) in enumerate(
        zip(source_events, translated_events, speakers, scores),
        start=1,
    ):
        turns.append(
            SpeakerTurn(
                index=index,
                start=source.start,
                end=source.end,
                source_text=source.plaintext.strip(),
                target_text=target.plaintext.strip(),
                speaker=speaker,
                score=score,
            )
        )
    return turns


def assign_speakers(
    source_events: list[pysubs2.SSAEvent],
    vocal_stem: Path,
    asr_audio: Path,
    work_dir: Path,
    config: SpeakerDubConfig,
) -> tuple[list[str], float, list[float | None]]:
    if config.speaker_method == "none":
        return ["SPEAKER_00" for _ in source_events], -1.0, [None for _ in source_events]
    if config.speaker_method == "pyannote":
        return assign_speakers_by_pyannote(source_events, asr_audio, work_dir, config)
    if config.speaker_method == "speechbrain":
        return assign_speakers_by_speechbrain(source_events, vocal_stem, config)
    return assign_speakers_by_embeddings(source_events, vocal_stem, config)


def process_video(video_path: Path, config: SpeakerDubConfig) -> Path:
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    sample_name = video_path.stem
    work_dir = config.output_dir / sample_name
    output_video = work_dir / f"{sample_name}.speaker-preserve-mix.mp4"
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

    translated_events = translate_events(source_events, config.source_language, config.target_language)
    speakers, cluster_score, scores = assign_speakers(source_events, vocal_stem, asr_audio, work_dir, config)
    turns = build_turns(source_events, translated_events, speakers, scores)
    voice_map = speaker_voice_map(speakers, config.speaker_voices, config.voice)

    write_srt(source_events, work_dir / f"{sample_name}.{config.source_language}.srt")
    write_srt(translated_events, work_dir / f"{sample_name}.{config.target_language}.srt")
    write_srt(speaker_srt_events(turns, translated=False), work_dir / f"{sample_name}.speaker.{config.source_language}.srt")
    write_srt(speaker_srt_events(turns, translated=True), work_dir / f"{sample_name}.speaker.{config.target_language}.srt")

    map_path = export_speaker_artifacts(
        turns,
        vocal_stem,
        work_dir,
        sample_name,
        voice_map,
        cluster_score,
        config,
    )
    print(f"Speaker map: {map_path}", flush=True)
    for speaker, voice in voice_map.items():
        count = sum(1 for turn in turns if turn.speaker == speaker)
        print(f"  {speaker}: events={count}, voice={voice}", flush=True)

    tts_audio = synthesize_speaker_timed_audio(turns, voice_map, total_ms, sample_name, work_dir, config)
    mixed_audio = work_dir / f"{sample_name}.speaker-preserve-mix.wav"
    mix_dub_with_background(tts_audio, background_stem, mixed_audio, total_ms, config)

    replace_video_audio(video_path, mixed_audio, output_video)
    print(f"Done: {output_video}", flush=True)
    return output_video


def parse_voice_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Speaker-aware Japanese-to-English dubber with reviewable voice buckets."
    )
    parser.add_argument("videos", nargs="+", type=Path, help="Input videos to dub.")
    parser.add_argument("--model", default="small", help="faster-whisper model name.")
    parser.add_argument("--source-language", default="ja", help="Whisper/translator source language code.")
    parser.add_argument("--target-language", default="en", help="Translator target language code.")
    parser.add_argument("--voice", default="en-US-AnaNeural", help="Default Edge-TTS voice name.")
    parser.add_argument(
        "--speaker-voices",
        help="Comma-separated Edge-TTS voices assigned round-robin to speaker buckets.",
    )
    parser.add_argument("--compute-type", default="int8", help="faster-whisper compute type.")
    parser.add_argument("--output-dir", default=Path("workspace/dub-speakers"), type=Path)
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
    parser.add_argument("--background-gain", default=0.0, type=float, help="no_vocals gain in dB before mixing.")
    parser.add_argument(
        "--speaker-method",
        choices=["speechbrain", "embeddings", "pyannote", "none"],
        default="embeddings",
        help="Speaker assignment method. speechbrain is stronger but downloads model weights.",
    )
    parser.add_argument("--num-speakers", type=int, help="Known number of speakers.")
    parser.add_argument("--min-speakers", default=1, type=int, help="Minimum speakers when estimating.")
    parser.add_argument("--max-speakers", default=4, type=int, help="Maximum speakers when estimating.")
    parser.add_argument(
        "--cluster-min-score",
        default=0.04,
        type=float,
        help="Fallback to one speaker below this silhouette score when min-speakers allows it.",
    )
    parser.add_argument("--speechbrain-model", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--speechbrain-device", help="SpeechBrain device override, for example cpu or cuda.")
    parser.add_argument("--embedding-window-ms", default=2400, type=int)
    parser.add_argument("--embedding-hop-ms", default=1200, type=int)
    parser.add_argument("--embedding-min-ms", default=1000, type=int)
    parser.add_argument("--reference-padding-ms", default=80, type=int)
    parser.add_argument("--max-reference-seconds", default=20.0, type=float)
    parser.add_argument("--write-event-clips", action="store_true")
    parser.add_argument("--pyannote-model", default="pyannote/speaker-diarization-3.1")
    parser.add_argument("--hf-token")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    require_binary("ffmpeg")
    require_binary("ffprobe")
    require_demucs()

    config = SpeakerDubConfig(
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
        speaker_method=args.speaker_method,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        cluster_min_score=args.cluster_min_score,
        speechbrain_model=args.speechbrain_model,
        speechbrain_device=args.speechbrain_device,
        embedding_window_ms=args.embedding_window_ms,
        embedding_hop_ms=args.embedding_hop_ms,
        embedding_min_ms=args.embedding_min_ms,
        speaker_voices=parse_voice_list(args.speaker_voices),
        reference_padding_ms=args.reference_padding_ms,
        max_reference_seconds=args.max_reference_seconds,
        write_event_clips=args.write_event_clips,
        pyannote_model=args.pyannote_model,
        hf_token=args.hf_token,
    )
    if config.hf_token is None:
        import os

        config.hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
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
