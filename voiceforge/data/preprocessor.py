"""Offline data preprocessing: feature extraction and filelist generation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm


def preprocess_dataset(
    audio_dir: str | Path,
    output_dir: str | Path,
    sample_rate: int = 22050,
    n_mels: int = 80,
    filelist_output: Optional[str | Path] = None,
) -> None:
    """Preprocess a dataset: extract mel spectrograms and generate filelist.

    Expects audio_dir to contain speaker subdirectories:
        audio_dir/
            speaker_001/
                utt_001.wav
                utt_002.wav
            speaker_002/
                ...

    Args:
        audio_dir: Root directory of raw audio.
        output_dir: Where to save extracted features.
        sample_rate: Target sample rate.
        n_mels: Number of mel bins.
        filelist_output: Path for output filelist. If None, writes to output_dir.
    """
    from omegaconf import OmegaConf

    from voiceforge.audio.features import FeatureExtractor
    from voiceforge.audio.io import load_wav

    audio_dir = Path(audio_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = OmegaConf.create({
        "sample_rate": sample_rate,
        "n_mels": n_mels,
        "n_fft": 1024,
        "hop_length": 256,
        "win_length": 1024,
        "fmin": 0,
        "fmax": 8000,
    })
    extractor = FeatureExtractor(config)

    # Discover audio files
    audio_files = sorted(
        list(audio_dir.rglob("*.wav"))
        + list(audio_dir.rglob("*.flac"))
        + list(audio_dir.rglob("*.mp3"))
    )

    if not audio_files:
        print(f"No audio files found in {audio_dir}")
        return

    # Build speaker mapping
    speaker_map: dict[str, int] = {}
    filelist_entries: list[str] = []

    for audio_path in tqdm(audio_files, desc="Preprocessing"):
        # Infer speaker from parent directory
        speaker_name = audio_path.parent.name
        if speaker_name not in speaker_map:
            speaker_map[speaker_name] = len(speaker_map)
        speaker_id = speaker_map[speaker_name]

        # Load and extract features
        import torch

        wav, _ = load_wav(str(audio_path), sr=sample_rate, mono=True)
        wav_tensor = torch.from_numpy(wav).float()

        mel = extractor.mel_spectrogram(wav_tensor)  # [n_mels, T]
        mel_np = mel.numpy()

        # Save mel
        rel_path = audio_path.relative_to(audio_dir)
        mel_path = output_dir / rel_path.with_suffix(".npy")
        mel_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(mel_path), mel_np)

        # Filelist entry: audio_path|text|speaker_id
        filelist_entries.append(f"{audio_path}||{speaker_id}")

    # Write filelist
    if filelist_output is None:
        filelist_output = output_dir / "filelist.txt"
    filelist_output = Path(filelist_output)
    filelist_output.parent.mkdir(parents=True, exist_ok=True)

    with open(filelist_output, "w", encoding="utf-8") as f:
        f.write("\n".join(filelist_entries))

    # Save speaker mapping
    import json
    with open(output_dir / "speaker_map.json", "w", encoding="utf-8") as f:
        json.dump(speaker_map, f, ensure_ascii=False, indent=2)

    print(f"Preprocessed {len(filelist_entries)} files from {len(speaker_map)} speakers")
    print(f"Filelist: {filelist_output}")
    print(f"Speaker map: {output_dir / 'speaker_map.json'}")
