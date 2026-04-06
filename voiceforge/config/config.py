"""Configuration loading, merging, and validation using OmegaConf."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Sequence

from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path) -> DictConfig:
    """Load a single YAML config file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    cfg = OmegaConf.load(path)
    return cfg  # type: ignore[return-value]


def merge_configs(
    base_path: str | Path,
    task_path: Optional[str | Path] = None,
    cli_overrides: Optional[Sequence[str]] = None,
) -> DictConfig:
    """Merge configs with priority: base < task < CLI overrides.

    Args:
        base_path: Path to base.yaml with global defaults.
        task_path: Optional path to task-specific config (e.g. tts/vits_base.yaml).
        cli_overrides: Dotlist overrides from command line (e.g. ["training.lr=1e-4"]).

    Returns:
        Merged DictConfig.
    """
    configs: List[DictConfig] = [load_config(base_path)]

    if task_path is not None:
        configs.append(load_config(task_path))

    if cli_overrides:
        configs.append(OmegaConf.from_dotlist(list(cli_overrides)))

    merged = OmegaConf.merge(*configs)
    OmegaConf.resolve(merged)
    return merged  # type: ignore[return-value]


def config_from_args(args: Optional[Sequence[str]] = None) -> DictConfig:
    """Build config from script arguments.

    Expects: --config <task_yaml> [dotlist overrides ...]
    Automatically loads configs/base.yaml as the base.
    """
    if args is None:
        args = sys.argv[1:]

    args = list(args)
    task_path: Optional[str] = None
    overrides: list[str] = []

    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            task_path = args[i + 1]
            i += 2
        else:
            overrides.append(args[i])
            i += 1

    # Resolve base.yaml relative to project root
    base_candidates = [
        Path("configs/base.yaml"),
        Path(__file__).resolve().parents[2] / "configs" / "base.yaml",
    ]
    base_path: Optional[Path] = None
    for p in base_candidates:
        if p.exists():
            base_path = p
            break

    if base_path is None:
        raise FileNotFoundError(
            "configs/base.yaml not found. Run from project root or set --config."
        )

    return merge_configs(base_path, task_path, overrides or None)
