"""Mixed Chinese-English text detection and segmentation."""

from __future__ import annotations

import re
from enum import Enum
from typing import List, NamedTuple


class Lang(Enum):
    ZH = "zh"
    EN = "en"
    PUNCT = "punct"
    NUMBER = "number"


class TextSegment(NamedTuple):
    text: str
    lang: Lang


# Unicode ranges for CJK characters
_CJK_PATTERN = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\u2e80-\u2eff\u3000-\u303f\uf900-\ufaff]+"
)
_EN_PATTERN = re.compile(r"[a-zA-Z]+(?:['\-][a-zA-Z]+)*")
_NUM_PATTERN = re.compile(r"\d+\.?\d*")
_PUNCT_PATTERN = re.compile(r"[,.!?;:\"\'\-\(\)\s]+")


def detect_language(text: str) -> str:
    """Detect dominant language of text.

    Returns:
        "zh" if mostly Chinese, "en" if mostly English, "mixed" if both.
    """
    zh_chars = len(_CJK_PATTERN.findall(text))
    en_chars = len(_EN_PATTERN.findall(text))

    if zh_chars > 0 and en_chars > 0:
        return "mixed"
    elif zh_chars > 0:
        return "zh"
    elif en_chars > 0:
        return "en"
    return "en"  # default


def segment_text(text: str) -> List[TextSegment]:
    """Segment mixed-language text into language-homogeneous chunks.

    Args:
        text: Input text potentially containing Chinese, English, numbers,
              and punctuation.

    Returns:
        List of TextSegment with text and detected language.

    Example:
        "今天天气nice, 温度23度" ->
        [("今天天气", ZH), ("nice", EN), (", ", PUNCT),
         ("温度", ZH), ("23", NUMBER), ("度", ZH)]
    """
    segments: List[TextSegment] = []
    pos = 0

    while pos < len(text):
        # Try matching CJK
        m = _CJK_PATTERN.match(text, pos)
        if m:
            segments.append(TextSegment(m.group(), Lang.ZH))
            pos = m.end()
            continue

        # Try matching English
        m = _EN_PATTERN.match(text, pos)
        if m:
            segments.append(TextSegment(m.group(), Lang.EN))
            pos = m.end()
            continue

        # Try matching numbers
        m = _NUM_PATTERN.match(text, pos)
        if m:
            segments.append(TextSegment(m.group(), Lang.NUMBER))
            pos = m.end()
            continue

        # Try matching punctuation/space
        m = _PUNCT_PATTERN.match(text, pos)
        if m:
            segments.append(TextSegment(m.group(), Lang.PUNCT))
            pos = m.end()
            continue

        # Single unknown character
        segments.append(TextSegment(text[pos], Lang.PUNCT))
        pos += 1

    return segments


def merge_segments_for_g2p(segments: List[TextSegment]) -> List[TextSegment]:
    """Merge adjacent segments of the same language for batch G2P.

    Numbers are assigned to the language of surrounding context.
    """
    if not segments:
        return []

    merged: List[TextSegment] = []
    for seg in segments:
        # Treat numbers based on context
        if seg.lang == Lang.NUMBER:
            # Check previous segment's language
            if merged and merged[-1].lang in (Lang.ZH, Lang.EN):
                prev = merged[-1]
                merged[-1] = TextSegment(prev.text + seg.text, prev.lang)
                continue
            # Default: treat numbers as Chinese
            if merged and merged[-1].lang == Lang.ZH:
                prev = merged[-1]
                merged[-1] = TextSegment(prev.text + seg.text, Lang.ZH)
                continue

        # Merge adjacent same-language segments
        if merged and seg.lang == merged[-1].lang:
            prev = merged[-1]
            merged[-1] = TextSegment(prev.text + seg.text, seg.lang)
        else:
            merged.append(seg)

    return merged
