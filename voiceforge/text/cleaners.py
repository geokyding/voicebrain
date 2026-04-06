"""Text cleaning and normalization."""

from __future__ import annotations

import re


def basic_cleaners(text: str) -> str:
    """Basic pipeline: lowercase + collapse whitespace."""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_numbers_zh(text: str) -> str:
    """Convert Arabic numerals to Chinese characters."""
    try:
        import cn2an

        # Match pure numbers (integer and decimal)
        def _replace(m: re.Match) -> str:
            try:
                return cn2an.an2cn(m.group())
            except Exception:
                return m.group()

        text = re.sub(r"\d+\.?\d*", _replace, text)
    except ImportError:
        pass
    return text


def normalize_numbers_en(text: str) -> str:
    """Simple English number normalization."""
    # Basic number-to-word for small numbers
    _num_words = {
        "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
        "10": "ten", "11": "eleven", "12": "twelve",
    }

    def _replace(m: re.Match) -> str:
        return _num_words.get(m.group(), m.group())

    text = re.sub(r"\b\d{1,2}\b", _replace, text)
    return text


def normalize_punctuation(text: str) -> str:
    """Normalize full-width punctuation to half-width."""
    _mapping = {
        "\u3002": ".",
        "\uff0c": ",",
        "\uff1f": "?",
        "\uff01": "!",
        "\uff1b": ";",
        "\uff1a": ":",
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\uff08": "(",
        "\uff09": ")",
        "\u2014": "-",
        "\u2026": "...",
    }
    for full, half in _mapping.items():
        text = text.replace(full, half)
    return text


def clean_chinese(text: str) -> str:
    """Clean Chinese text: normalize punctuation + numbers."""
    text = normalize_punctuation(text)
    text = normalize_numbers_zh(text)
    text = basic_cleaners(text)
    return text


def clean_english(text: str) -> str:
    """Clean English text: lowercase + normalize."""
    text = text.lower()
    text = normalize_numbers_en(text)
    text = basic_cleaners(text)
    return text


def clean_text(text: str, language: str = "auto") -> str:
    """Dispatch to language-specific cleaner.

    Args:
        text: Raw input text.
        language: "zh", "en", or "auto".

    Returns:
        Cleaned text.
    """
    text = normalize_punctuation(text)
    text = basic_cleaners(text)

    if language == "zh":
        return clean_chinese(text)
    elif language == "en":
        return clean_english(text)
    else:
        # Auto mode: apply both conservatively
        text = normalize_numbers_zh(text)
        return text
