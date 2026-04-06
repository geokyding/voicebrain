"""Batch evaluation tool."""

import argparse
import json
from pathlib import Path

from voiceforge.utils.logging import get_logger

logger = get_logger("evaluate")


def main():
    parser = argparse.ArgumentParser(description="Evaluate models")
    parser.add_argument("--task", required=True, choices=["tts", "sv", "vc"],
                        help="Task: tts (TTS quality), sv (speaker verification EER), vc (voice conversion)")
    parser.add_argument("--model-dir", required=True, help="Model directory")
    parser.add_argument("--test-file", required=True, help="Test filelist")
    parser.add_argument("--output", default="eval_results.json", help="Results output path")
    args = parser.parse_args()

    if args.task == "sv":
        evaluate_speaker_verification(args)
    elif args.task == "tts":
        logger.info("TTS evaluation requires MOS scoring (human evaluation)")
        logger.info("Automated metrics: mel cepstral distortion, speaker similarity")
    elif args.task == "vc":
        logger.info("VC evaluation: speaker similarity + content preservation")


def evaluate_speaker_verification(args):
    """Evaluate speaker verification (compute EER)."""
    import numpy as np

    from voiceforge.inference.pipeline import VoiceForgePipeline
    from voiceforge.utils.metrics import compute_eer

    pipeline = VoiceForgePipeline.from_pretrained(args.model_dir)

    scores = []
    labels = []

    with open(args.test_file) as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 3:
                continue
            audio1, audio2, label = parts[0], parts[1], int(parts[2])
            _, score = pipeline.verify(audio1, audio2)
            scores.append(score)
            labels.append(label)

    if scores:
        eer, threshold = compute_eer(np.array(scores), np.array(labels))
        results = {"eer": eer, "threshold": threshold, "n_trials": len(scores)}
        logger.info(f"EER: {eer:.4f}, Threshold: {threshold:.4f}, Trials: {len(scores)}")

        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
