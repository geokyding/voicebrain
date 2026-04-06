"""English grapheme-to-phoneme conversion using g2p_en."""

from __future__ import annotations

import re
from typing import List


def english_g2p(text: str) -> List[str]:
    """Convert English text to ARPAbet phoneme sequence.

    Uses the g2p_en library for grapheme-to-phoneme conversion.

    Args:
        text: English text string.

    Returns:
        List of ARPAbet phoneme tokens (e.g., ["HH", "AH0", "L", "OW1"]).
    """
    from g2p_en import G2p

    _g2p = G2p()
    phonemes_raw = _g2p(text)

    phonemes: List[str] = []
    for p in phonemes_raw:
        p = p.strip()
        if not p:
            continue
        if p == " ":
            phonemes.append(" ")
        elif p in ",.!?;:":
            phonemes.append(p)
        elif _is_arpabet(p):
            phonemes.append(p)
        # Skip non-phoneme tokens

    return phonemes


_ARPABET_PATTERN = re.compile(r"^[A-Z]{1,3}[012]?$")


def _is_arpabet(s: str) -> bool:
    """Check if string looks like a valid ARPAbet phoneme."""
    return bool(_ARPABET_PATTERN.match(s))


def english_to_phoneme_ids(text: str) -> List[str]:
    """Convert English text to phoneme tokens for the symbol table.

    This is the main entry point for English G2P.
    """
    return english_g2p(text)
