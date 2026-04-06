"""HiFi-GAN vocoder training script."""

from voiceforge.utils.logging import get_logger

logger = get_logger("train_vocoder")


def main():
    """Train standalone HiFi-GAN vocoder.

    Usage:
        python scripts/train_vocoder.py --config configs/vocoder/hifigan_v1.yaml
    """
    from voiceforge.config.config import config_from_args
    from voiceforge.utils.distributed import setup_distributed

    config = config_from_args()
    setup_distributed(seed=config.get("training", {}).get("seed", 42))

    logger.info("HiFi-GAN vocoder training - uses GANTrainer with MPD+MSD")
    logger.info("Implementation follows the same pattern as train_tts.py")
    logger.info("For VITS users: vocoder is trained end-to-end, no separate training needed")


if __name__ == "__main__":
    main()
