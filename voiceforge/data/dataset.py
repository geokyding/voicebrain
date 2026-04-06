"""Base dataset class and filelist parsing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from torch.utils.data import Dataset


class BaseAudioDataset(Dataset):
    """Base dataset that reads a pipe-delimited filelist.

    Filelist format (one entry per line):
        audio_path|text|speaker_id

    Subclasses override __getitem__ to return task-specific data.
    """

    def __init__(
        self,
        filelist_path: str | Path,
        data_root: Optional[str | Path] = None,
    ) -> None:
        self.data_root = Path(data_root) if data_root else None
        self.items = self._parse_filelist(filelist_path)

    def _parse_filelist(self, path: str | Path) -> List[Dict[str, str]]:
        items: List[Dict[str, str]] = []
        path = Path(path)
        if not path.exists():
            return items

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("|")
                item: Dict[str, str] = {"audio_path": parts[0]}
                if len(parts) > 1:
                    item["text"] = parts[1]
                if len(parts) > 2:
                    item["speaker_id"] = parts[2]
                if len(parts) > 3:
                    item["speaker_embed_path"] = parts[3]
                items.append(item)
        return items

    def _resolve_path(self, rel_path: str) -> Path:
        p = Path(rel_path)
        if p.is_absolute():
            return p
        if self.data_root:
            return self.data_root / p
        return p

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        raise NotImplementedError
