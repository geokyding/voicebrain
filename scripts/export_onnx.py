"""ONNX model export script."""

import argparse

import torch

from voiceforge.utils.logging import get_logger

logger = get_logger("export_onnx")


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--model-dir", required=True, help="Pretrained model directory")
    parser.add_argument("--output", required=True, help="Output ONNX path")
    parser.add_argument("--model-type", default="tts", choices=["tts", "speaker_encoder", "vocoder"])
    args = parser.parse_args()

    from pathlib import Path

    from voiceforge.config.registry import ENCODER_REGISTRY, MODEL_REGISTRY, VOCODER_REGISTRY
    from voiceforge.utils.checkpoint import load_model_only

    model_dir = Path(args.model_dir)

    if args.model_type == "speaker_encoder":
        model = ENCODER_REGISTRY.build("ge2e")
        load_model_only(model_dir / "speaker_encoder.pt", model)
        model.eval()

        dummy_mel = torch.randn(1, 80, 300)
        torch.onnx.export(
            model, dummy_mel, args.output,
            input_names=["mel"],
            output_names=["embedding"],
            dynamic_axes={"mel": {0: "batch", 2: "time"}},
            opset_version=14,
        )

    elif args.model_type == "vocoder":
        model = VOCODER_REGISTRY.build("hifigan_v1")
        load_model_only(model_dir / "vocoder.pt", model)
        model.eval()
        model.remove_weight_norm()

        dummy_mel = torch.randn(1, 80, 100)
        torch.onnx.export(
            model, dummy_mel, args.output,
            input_names=["mel"],
            output_names=["waveform"],
            dynamic_axes={"mel": {0: "batch", 2: "time"}},
            opset_version=14,
        )

    else:
        logger.info("TTS ONNX export requires custom handling due to complex control flow.")
        logger.info("Consider using torch.jit.script or TorchScript instead.")
        return

    logger.info(f"Exported {args.model_type} to {args.output}")


if __name__ == "__main__":
    main()
