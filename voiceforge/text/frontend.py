"""Unified text frontend for Chinese, English, and mixed-language input."""

from __future__ import annotations

from typing import List

import torch

from voiceforge.text.cleaners import clean_text
from voiceforge.text.mix_lingual import (
    Lang,
    detect_language,
    merge_segments_for_g2p,
    segment_text,
)
from voiceforge.text.symbols import BLANK_ID, symbol_to_id


class TextFrontend:
    """Unified text-to-phoneme-ID pipeline supporting Chinese, English,
    and mixed-language input.

    Args:
        language: "zh", "en", or "auto" for automatic detection.
        add_blank: Insert blank tokens between phonemes (for VITS).
    """

    def __init__(self, language: str = "auto", add_blank: bool = True) -> None:
        self.language = language
        self.add_blank = add_blank

    def __call__(self, text: str) -> torch.LongTensor:
        """Full pipeline: text -> cleaned -> phonemes -> IDs.

        Args:
            text: Input text string.

        Returns:
            LongTensor of phoneme IDs.
        """
        phonemes = self.text_to_phonemes(text)
        ids = self.phonemes_to_ids(phonemes)

        if self.add_blank:
            ids = self._intersperse_blanks(ids)

        return torch.LongTensor(ids)

    def text_to_phonemes(self, text: str) -> List[str]:
        """Convert text to phoneme token list.

        Handles mixed Chinese/English text by segmenting and dispatching
        to language-specific G2P converters.
        """
        lang = self.language
        if lang == "auto":
            lang = detect_language(text)

        if lang == "zh":
            return self._g2p_chinese(text)
        elif lang == "en":
            return self._g2p_english(text)
        else:
            # Mixed language
            return self._g2p_mixed(text)

    def _g2p_chinese(self, text: str) -> List[str]:
        """Chinese G2P pipeline."""
        from voiceforge.text.mandarin import chinese_g2p

        text = clean_text(text, "zh")
        return chinese_g2p(text)

    def _g2p_english(self, text: str) -> List[str]:
        """English G2P pipeline."""
        from voiceforge.text.english import english_g2p

        text = clean_text(text, "en")
        return english_g2p(text)

    def _g2p_mixed(self, text: str) -> List[str]:
        """Mixed Chinese-English G2P pipeline."""
        from voiceforge.text.english import english_g2p
        from voiceforge.text.mandarin import chinese_g2p

        text = clean_text(text, "auto")
        segments = segment_text(text)
        segments = merge_segments_for_g2p(segments)

        phonemes: List[str] = []
        for seg in segments:
            if seg.lang == Lang.ZH:
                phonemes.extend(chinese_g2p(seg.text))
            elif seg.lang == Lang.EN:
                phonemes.extend(english_g2p(seg.text))
            elif seg.lang == Lang.PUNCT:
                for ch in seg.text:
                    if ch.strip() and ch in symbol_to_id:
                        phonemes.append(ch)
                    elif ch == " ":
                        phonemes.append(" ")

        return phonemes

    def phonemes_to_ids(self, phonemes: List[str]) -> List[int]:
        """Map phoneme tokens to integer IDs."""
        ids: List[int] = []
        for p in phonemes:
            if p in symbol_to_id:
                ids.append(symbol_to_id[p])
            # Skip unknown phonemes silently
        return ids

    def _intersperse_blanks(self, ids: List[int]) -> List[int]:
        """Insert blank token between each phoneme ID (for VITS)."""
        result = [BLANK_ID] * (len(ids) * 2 + 1)
        result[1::2] = ids
        return result

    def detect_language(self, text: str) -> str:
        """Detect language of text."""
        return detect_language(text)
