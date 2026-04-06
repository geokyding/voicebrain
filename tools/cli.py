"""VoiceForge CLI: unified command-line interface."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="voiceforge",
    help="VoiceForge - Extensible voice generation framework",
    add_completion=False,
)
console = Console()


@app.command()
def synthesize(
    text: str = typer.Option(..., "--text", "-t", help="Input text"),
    model_dir: str = typer.Option(..., "--model-dir", "-m", help="Model directory"),
    speaker: Optional[str] = typer.Option(None, "--speaker", "-s", help="Reference audio or speaker name"),
    output: str = typer.Option("output.wav", "--output", "-o", help="Output WAV path"),
    speed: float = typer.Option(1.0, "--speed", help="Speech speed"),
    language: str = typer.Option("auto", "--language", "-l", help="Language: zh/en/auto"),
    device: str = typer.Option("auto", "--device", help="Device: cuda/cpu/auto"),
):
    """Synthesize speech from text (TTS with optional voice cloning)."""
    from voiceforge.inference.pipeline import VoiceForgePipeline

    console.print(f"[bold]Loading models from {model_dir}...[/bold]")
    pipeline = VoiceForgePipeline.from_pretrained(model_dir, device=device, language=language)

    console.print(f"[bold]Synthesizing:[/bold] {text}")
    wav = pipeline.synthesize(text, speaker=speaker, speed=speed, output_path=output)

    console.print(f"[green]Done![/green] {len(wav)} samples -> {output}")


@app.command()
def verify(
    audio1: str = typer.Option(..., "--audio1", help="First audio file"),
    audio2: str = typer.Option(..., "--audio2", help="Second audio file"),
    model_dir: str = typer.Option(..., "--model-dir", "-m", help="Model directory"),
    device: str = typer.Option("auto", "--device"),
):
    """Verify if two audio files are from the same speaker."""
    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained(model_dir, device=device)
    is_same, score = pipeline.verify(audio1, audio2)

    table = Table(title="Speaker Verification Result")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Same Speaker", "[green]Yes[/green]" if is_same else "[red]No[/red]")
    table.add_row("Similarity", f"{score:.4f}")
    console.print(table)


@app.command()
def identify(
    audio: str = typer.Option(..., "--audio", help="Audio file to identify"),
    model_dir: str = typer.Option(..., "--model-dir", "-m", help="Model directory"),
    enrolled_dir: Optional[str] = typer.Option(None, "--enrolled-dir", help="Enrolled speakers dir"),
    top_k: int = typer.Option(5, "--top-k", help="Number of top matches"),
    device: str = typer.Option("auto", "--device"),
):
    """Identify speaker from enrolled set."""
    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained(model_dir, device=device)

    if enrolled_dir:
        enrolled_path = Path(enrolled_dir)
        for speaker_dir in enrolled_path.iterdir():
            if speaker_dir.is_dir():
                audios = list(speaker_dir.glob("*.wav"))
                if audios:
                    pipeline.enroll_speaker(speaker_dir.name, [str(a) for a in audios])

    results = pipeline.identify(audio, top_k=top_k)

    table = Table(title="Speaker Identification Results")
    table.add_column("Rank", style="dim")
    table.add_column("Speaker", style="cyan")
    table.add_column("Similarity", style="bold")

    for i, (name, score) in enumerate(results, 1):
        table.add_row(str(i), name, f"{score:.4f}")

    console.print(table)


@app.command()
def convert(
    source: str = typer.Option(..., "--source", help="Source audio file"),
    target_speaker: str = typer.Option(..., "--target-speaker", help="Target speaker audio"),
    model_dir: str = typer.Option(..., "--model-dir", "-m", help="Model directory"),
    output: str = typer.Option("converted.wav", "--output", "-o", help="Output WAV path"),
    device: str = typer.Option("auto", "--device"),
):
    """Convert source audio to target speaker's voice."""
    from voiceforge.inference.pipeline import VoiceForgePipeline

    console.print(f"[bold]Loading models...[/bold]")
    pipeline = VoiceForgePipeline.from_pretrained(model_dir, device=device)

    console.print(f"[bold]Converting voice...[/bold]")
    wav = pipeline.convert(source, target_speaker, output_path=output)

    console.print(f"[green]Done![/green] {len(wav)} samples -> {output}")


@app.command()
def encode(
    audio: str = typer.Option(..., "--audio", help="Audio file"),
    model_dir: str = typer.Option(..., "--model-dir", "-m", help="Model directory"),
    output: str = typer.Option("embedding.npy", "--output", "-o", help="Output .npy path"),
    device: str = typer.Option("auto", "--device"),
):
    """Extract speaker embedding from audio."""
    import numpy as np

    from voiceforge.inference.pipeline import VoiceForgePipeline

    pipeline = VoiceForgePipeline.from_pretrained(model_dir, device=device)
    embedding = pipeline.encode_speaker(audio)

    np.save(output, embedding.numpy())
    console.print(f"[green]Saved embedding[/green] ({embedding.shape[0]}D) -> {output}")


@app.command()
def preprocess(
    audio_dir: str = typer.Option(..., "--audio-dir", help="Raw audio directory"),
    output_dir: str = typer.Option(..., "--output-dir", help="Output directory"),
    sample_rate: int = typer.Option(22050, "--sample-rate"),
    n_mels: int = typer.Option(80, "--n-mels"),
):
    """Preprocess audio dataset."""
    from voiceforge.data.preprocessor import preprocess_dataset

    preprocess_dataset(audio_dir, output_dir, sample_rate, n_mels)


@app.command()
def info():
    """Show VoiceForge version and configuration."""
    from voiceforge import __version__
    from voiceforge.config.registry import (
        ENCODER_REGISTRY,
        MODEL_REGISTRY,
        VOCODER_REGISTRY,
    )
    from voiceforge.text.symbols import NUM_SYMBOLS

    table = Table(title="VoiceForge Info")
    table.add_column("Item", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Version", __version__)
    table.add_row("Phoneme Symbols", str(NUM_SYMBOLS))
    table.add_row("Registered Models", ", ".join(MODEL_REGISTRY.registered_names) or "None")
    table.add_row("Registered Encoders", ", ".join(ENCODER_REGISTRY.registered_names) or "None")
    table.add_row("Registered Vocoders", ", ".join(VOCODER_REGISTRY.registered_names) or "None")
    console.print(table)


if __name__ == "__main__":
    app()
