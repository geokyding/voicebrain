"""Voice conversion script."""

import argparse

from voiceforge.utils.logging import get_logger

logger = get_logger("convert")


def main():
    parser = argparse.ArgumentParser(description="Convert voice")
    parser.add_argument("--source", required=True, help="Source audio path")
    parser.add_argument("--target-speaker", required=True, help="Target speaker audio")
    parser.add_argument("--model-dir", required=True, help="Pretrained model directory")
    parser.add_argument("--output", default="converted.wav", help="Output WAV path")
    args = parser.parse_args()

    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained(args.model_dir)
    wav = pipeline.convert(args.source, args.target_speaker, output_path=args.output)
    logger.info(f"Converted {len(wav)} samples -> {args.output}")


if __name__ == "__main__":
    main()
