"""Speaker identification script."""

import argparse

from voiceforge.utils.logging import get_logger

logger = get_logger("identify")


def main():
    parser = argparse.ArgumentParser(description="Identify or verify speakers")
    sub = parser.add_subparsers(dest="command", required=True)

    # Verify
    verify_p = sub.add_parser("verify", help="Verify two audio files")
    verify_p.add_argument("--audio1", required=True)
    verify_p.add_argument("--audio2", required=True)
    verify_p.add_argument("--model-dir", required=True)

    # Identify
    id_p = sub.add_parser("identify", help="Identify speaker")
    id_p.add_argument("--audio", required=True)
    id_p.add_argument("--model-dir", required=True)
    id_p.add_argument("--enrolled-dir", help="Directory of enrolled speaker embeddings")

    args = parser.parse_args()

    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained(args.model_dir)

    if args.command == "verify":
        is_same, score = pipeline.verify(args.audio1, args.audio2)
        logger.info(f"Same speaker: {is_same}, Similarity: {score:.4f}")

    elif args.command == "identify":
        results = pipeline.identify(args.audio, top_k=5)
        for name, score in results:
            logger.info(f"  {name}: {score:.4f}")


if __name__ == "__main__":
    main()
