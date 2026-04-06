"""TTS inference script."""

import argparse

from voiceforge.utils.logging import get_logger

logger = get_logger("synthesize")


def main():
    parser = argparse.ArgumentParser(description="Synthesize speech from text")
    parser.add_argument("--text", required=True, help="Input text")
    parser.add_argument("--model-dir", required=True, help="Pretrained model directory")
    parser.add_argument("--speaker", default=None, help="Reference audio or speaker name")
    parser.add_argument("--output", default="output.wav", help="Output WAV path")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()

    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained(
        args.model_dir, device=args.device, language=args.language
    )

    wav = pipeline.synthesize(
        args.text, speaker=args.speaker, speed=args.speed, output_path=args.output
    )

    logger.info(f"Generated {len(wav)} samples -> {args.output}")


if __name__ == "__main__":
    main()
