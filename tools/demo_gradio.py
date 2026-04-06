"""Gradio Web Demo for VoiceForge."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np


def create_demo(model_dir: str, device: str = "auto"):
    """Create Gradio demo interface.

    Args:
        model_dir: Path to pretrained model directory.
        device: Target device.

    Returns:
        Gradio Blocks app.
    """
    import gradio as gr

    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained(model_dir, device=device)
    SAMPLE_RATE = 22050

    # ========== TTS Tab ==========
    def tts_fn(text: str, ref_audio, speed: float, language: str):
        if not text.strip():
            return None
        speaker = ref_audio if ref_audio else None
        wav = pipeline.synthesize(text, speaker=speaker, speed=speed)
        return (SAMPLE_RATE, wav)

    # ========== Speaker Verification Tab ==========
    def verify_fn(audio1, audio2):
        if audio1 is None or audio2 is None:
            return "Please upload both audio files"
        is_same, score = pipeline.verify(audio1, audio2)
        result = "Same Speaker" if is_same else "Different Speakers"
        return f"{result} (similarity: {score:.4f})"

    # ========== Voice Conversion Tab ==========
    def convert_fn(source_audio, target_audio):
        if source_audio is None or target_audio is None:
            return None
        wav = pipeline.convert(source_audio, target_audio)
        return (SAMPLE_RATE, wav)

    # ========== Speaker Embedding Tab ==========
    def encode_fn(audio):
        if audio is None:
            return "Please upload an audio file"
        embedding = pipeline.encode_speaker(audio)
        return f"Embedding shape: {embedding.shape}\nFirst 10 values: {embedding[:10].tolist()}"

    # ========== Build UI ==========
    with gr.Blocks(title="VoiceForge Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# VoiceForge - Voice Generation Framework")
        gr.Markdown("TTS voice cloning, speaker recognition, and voice conversion")

        with gr.Tab("TTS / Voice Cloning"):
            with gr.Row():
                with gr.Column():
                    tts_text = gr.Textbox(
                        label="Input Text",
                        placeholder="Type Chinese, English, or mixed text...",
                        lines=3,
                    )
                    tts_ref = gr.Audio(label="Reference Audio (optional, for voice cloning)", type="filepath")
                    tts_speed = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="Speed")
                    tts_lang = gr.Dropdown(["auto", "zh", "en"], value="auto", label="Language")
                    tts_btn = gr.Button("Synthesize", variant="primary")
                with gr.Column():
                    tts_output = gr.Audio(label="Generated Audio", type="numpy")

            tts_btn.click(tts_fn, [tts_text, tts_ref, tts_speed, tts_lang], tts_output)

        with gr.Tab("Speaker Verification"):
            with gr.Row():
                with gr.Column():
                    sv_audio1 = gr.Audio(label="Audio 1", type="filepath")
                    sv_audio2 = gr.Audio(label="Audio 2", type="filepath")
                    sv_btn = gr.Button("Verify", variant="primary")
                with gr.Column():
                    sv_result = gr.Textbox(label="Result", lines=3)

            sv_btn.click(verify_fn, [sv_audio1, sv_audio2], sv_result)

        with gr.Tab("Voice Conversion"):
            with gr.Row():
                with gr.Column():
                    vc_source = gr.Audio(label="Source Audio", type="filepath")
                    vc_target = gr.Audio(label="Target Speaker Audio", type="filepath")
                    vc_btn = gr.Button("Convert", variant="primary")
                with gr.Column():
                    vc_output = gr.Audio(label="Converted Audio", type="numpy")

            vc_btn.click(convert_fn, [vc_source, vc_target], vc_output)

        with gr.Tab("Speaker Embedding"):
            with gr.Row():
                with gr.Column():
                    emb_audio = gr.Audio(label="Audio", type="filepath")
                    emb_btn = gr.Button("Extract Embedding", variant="primary")
                with gr.Column():
                    emb_result = gr.Textbox(label="Embedding Info", lines=5)

            emb_btn.click(encode_fn, [emb_audio], emb_result)

    return demo


def main():
    parser = argparse.ArgumentParser(description="VoiceForge Gradio Demo")
    parser.add_argument("--model-dir", default="checkpoints", help="Model directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = create_demo(args.model_dir, args.device)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
