"""Custom samplers for speaker-balanced and length-bucketed batching."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Iterator, List

from torch.utils.data import Sampler


class SpeakerBatchSampler(Sampler[List[int]]):
    """Sample batches with N speakers x M utterances per speaker.

    Used for GE2E speaker encoder training and speaker recognition.

    Args:
        speaker_ids: List of speaker IDs for each sample in the dataset.
        num_speakers_per_batch: Number of speakers per batch (N).
        num_utts_per_speaker: Number of utterances per speaker (M).
        shuffle: Shuffle speakers each epoch.
    """

    def __init__(
        self,
        speaker_ids: List[int],
        num_speakers_per_batch: int = 64,
        num_utts_per_speaker: int = 10,
        shuffle: bool = True,
    ) -> None:
        self.num_speakers_per_batch = num_speakers_per_batch
        self.num_utts_per_speaker = num_utts_per_speaker
        self.shuffle = shuffle

        # Group indices by speaker
        self.speaker_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, spk_id in enumerate(speaker_ids):
            self.speaker_to_indices[spk_id].append(idx)

        # Filter speakers with enough utterances
        self.valid_speakers = [
            spk for spk, indices in self.speaker_to_indices.items()
            if len(indices) >= num_utts_per_speaker
        ]

    def __iter__(self) -> Iterator[List[int]]:
        speakers = list(self.valid_speakers)
        if self.shuffle:
            random.shuffle(speakers)

        for i in range(0, len(speakers), self.num_speakers_per_batch):
            batch_speakers = speakers[i: i + self.num_speakers_per_batch]
            if len(batch_speakers) < self.num_speakers_per_batch:
                continue

            batch_indices: List[int] = []
            for spk in batch_speakers:
                indices = self.speaker_to_indices[spk]
                if len(indices) >= self.num_utts_per_speaker:
                    chosen = random.sample(indices, self.num_utts_per_speaker)
                else:
                    chosen = random.choices(indices, k=self.num_utts_per_speaker)
                batch_indices.extend(chosen)

            yield batch_indices

    def __len__(self) -> int:
        return len(self.valid_speakers) // self.num_speakers_per_batch


class LengthBucketSampler(Sampler[List[int]]):
    """Bucket sampler that groups samples by sequence length to minimize padding.

    Args:
        lengths: List of sequence lengths for each sample.
        batch_size: Number of samples per batch.
        num_buckets: Number of length buckets.
        shuffle: Shuffle within buckets.
    """

    def __init__(
        self,
        lengths: List[int],
        batch_size: int = 32,
        num_buckets: int = 10,
        shuffle: bool = True,
    ) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Sort indices by length
        sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])

        # Create buckets
        bucket_size = max(1, len(sorted_indices) // num_buckets)
        self.buckets: List[List[int]] = []
        for i in range(0, len(sorted_indices), bucket_size):
            bucket = sorted_indices[i: i + bucket_size]
            self.buckets.append(bucket)

    def __iter__(self) -> Iterator[List[int]]:
        if self.shuffle:
            random.shuffle(self.buckets)

        for bucket in self.buckets:
            indices = list(bucket)
            if self.shuffle:
                random.shuffle(indices)
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i: i + self.batch_size]
                if batch:
                    yield batch

    def __len__(self) -> int:
        return sum(
            max(1, len(bucket) // self.batch_size) for bucket in self.buckets
        )
