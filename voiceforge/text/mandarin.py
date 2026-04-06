"""Mandarin (Chinese) grapheme-to-phoneme conversion using pypinyin."""

from __future__ import annotations

import re
from typing import List

from pypinyin import Style, pinyin


def chinese_g2p(text: str) -> List[str]:
    """Convert Chinese text to phoneme sequence.

    Uses pypinyin to get pinyin with tones, then splits into
    initial + toned final format matching our symbol table.

    Args:
        text: Chinese text string.

    Returns:
        List of phoneme tokens (e.g., ["n", "i3", "#1", "h", "ao3"]).
    """
    # Get pinyin with tone numbers
    pinyins = pinyin(text, style=Style.TONE3, neutral_tone_with_five=True)

    phonemes: List[str] = []
    for i, py_list in enumerate(pinyins):
        py = py_list[0]

        # Skip non-Chinese characters (they return as-is)
        if not _is_pinyin(py):
            if py in ",.!?;:":
                phonemes.append(py)
            continue

        # Split into initial + final
        initial, final = _split_pinyin(py)
        if initial:
            phonemes.append(initial)
        if final:
            phonemes.append(final)

        # Add word boundary marker between characters
        if i < len(pinyins) - 1:
            next_py = pinyins[i + 1][0]
            if _is_pinyin(next_py):
                phonemes.append("#1")  # word-level pause

    return phonemes


def _is_pinyin(s: str) -> bool:
    """Check if string looks like a valid pinyin syllable."""
    return bool(re.match(r"^[a-z]+[1-5]$", s))


def _split_pinyin(py: str) -> tuple[str, str]:
    """Split a toned pinyin into (initial, toned_final).

    Examples:
        "ni3" -> ("n", "i3")
        "zhong1" -> ("zh", "ong1")
        "a1" -> ("", "a1")
    """
    # Extract tone number (last char)
    tone = py[-1]
    base = py[:-1]

    # List of valid initials (longest first for greedy matching)
    _initials = [
        "zh", "ch", "sh",
        "b", "p", "m", "f", "d", "t", "n", "l",
        "g", "k", "h", "j", "q", "x",
        "r", "z", "c", "s", "y", "w",
    ]

    initial = ""
    final = base
    for ini in _initials:
        if base.startswith(ini):
            initial = ini
            final = base[len(ini):]
            break

    # Re-attach tone to final
    toned_final = final + tone if final else ""

    return initial, toned_final


def chinese_to_phoneme_ids(text: str) -> List[str]:
    """Convert Chinese text to phoneme tokens for the symbol table.

    This is the main entry point for Chinese G2P.
    """
    return chinese_g2p(text)
