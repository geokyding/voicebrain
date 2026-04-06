"""Voice Activity Detection (VAD)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch


def energy_vad(
    wav: torch.Tensor | np.ndarray,
    sr: int = 22050,
    frame_length: int = 2048,
    hop_length: int = 512,
    threshold_db: float = -40.0,
    min_speech_duration: float = 0.3,
    min_silence_duration: float = 0.1,
) -> List[Tuple[int, int]]:
    """Simple energy-based VAD.

    Args:
        wav: Mono waveform, 1-D.
        sr: Sample rate.
        frame_length: Analysis window size in samples.
        hop_length: Hop size in samples.
        threshold_db: Energy threshold in dB.
        min_speech_duration: Minimum speech segment duration in seconds.
        min_silence_duration: Minimum silence duration to split in seconds.

    Returns:
        List of (start_sample, end_sample) tuples for speech segments.
    """
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().cpu().numpy()
    wav = wav.squeeze()

    n_frames = 1 + (len(wav) - frame_length) // hop_length
    if n_frames <= 0:
        return [(0, len(wav))]

    # Compute frame energies
    energies = np.array([
        np.sqrt(np.mean(wav[i * hop_length: i * hop_length + frame_length] ** 2))
        for i in range(n_frames)
    ])

    energy_db = 20 * np.log10(np.maximum(energies, 1e-10))
    is_speech = energy_db > threshold_db

    # Merge short silences
    min_silence_frames = int(min_silence_duration * sr / hop_length)
    silence_count = 0
    for i in range(len(is_speech)):
        if not is_speech[i]:
            silence_count += 1
        else:
            if 0 < silence_count < min_silence_frames:
                is_speech[i - silence_count: i] = True
            silence_count = 0

    # Extract segments
    min_speech_frames = int(min_speech_duration * sr / hop_length)
    segments: List[Tuple[int, int]] = []
    in_speech = False
    start = 0

    for i in range(len(is_speech)):
        if is_speech[i] and not in_speech:
            start = i
            in_speech = True
        elif not is_speech[i] and in_speech:
            if i - start >= min_speech_frames:
                start_sample = start * hop_length
                end_sample = min(i * hop_length + frame_length, len(wav))
                segments.append((start_sample, end_sample))
            in_speech = False

    # Handle trailing speech
    if in_speech and len(is_speech) - start >= min_speech_frames:
        segments.append((start * hop_length, len(wav)))

    return segments if segments else [(0, len(wav))]


def split_audio(
    wav: np.ndarray,
    sr: int = 22050,
    max_duration: float = 15.0,
    min_duration: float = 2.0,
    threshold_db: float = -40.0,
) -> List[np.ndarray]:
    """Split long audio into shorter segments using VAD.

    Args:
        wav: Mono waveform.
        sr: Sample rate.
        max_duration: Maximum segment duration in seconds.
        min_duration: Minimum segment duration in seconds.
        threshold_db: VAD energy threshold.

    Returns:
        List of waveform segments.
    """
    segments = energy_vad(wav, sr=sr, threshold_db=threshold_db)
    results: List[np.ndarray] = []

    for start, end in segments:
        seg = wav[start:end]
        duration = len(seg) / sr

        if duration < min_duration:
            continue
        elif duration > max_duration:
            # Split long segments further
            chunk_size = int(max_duration * sr)
            for i in range(0, len(seg), chunk_size):
                chunk = seg[i: i + chunk_size]
                if len(chunk) / sr >= min_duration:
                    results.append(chunk)
        else:
            results.append(seg)

    return results
