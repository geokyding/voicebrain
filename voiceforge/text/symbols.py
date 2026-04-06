"""Unified phoneme symbol table for Chinese and English."""

from __future__ import annotations

# Special tokens
_pad = "<pad>"
_bos = "<bos>"
_eos = "<eos>"
_blank = "<blank>"
_unk = "<unk>"
_space = " "

_special = [_pad, _bos, _eos, _blank, _unk]

# Punctuation (shared)
_punctuation = ["!", "?", ",", ".", ";", ":", "'", '"', "-", "(", ")"]

# Prosody markers
_prosody = ["#1", "#2", "#3"]  # word / phrase / sentence boundary

# Language switch token
_lang = ["<zh>", "<en>"]

# ============================================================================
# Chinese phonemes (Pinyin initials + finals with tones)
# ============================================================================

_zh_initials = [
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
    "y", "w",
]

# Finals with tone numbers (1-5, 5=neutral)
_zh_finals = [
    "a", "o", "e", "i", "u", "v",
    "ai", "ei", "ao", "ou",
    "an", "en", "ang", "eng", "ong",
    "ia", "ie", "iao", "iou", "ian", "in", "iang", "ing", "iong",
    "ua", "uo", "uai", "uei", "uan", "uen", "uang", "ueng",
    "va", "ve", "van", "vn",
    "er",
]

_zh_tones = ["1", "2", "3", "4", "5"]

# Build toned finals: a1, a2, ..., er5
_zh_toned_finals = [f"{f}{t}" for f in _zh_finals for t in _zh_tones]

# ============================================================================
# English phonemes (ARPAbet)
# ============================================================================

_en_vowels = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY",
    "IH", "IY",
    "OW", "OY",
    "UH", "UW",
]

# With stress markers (0, 1, 2)
_en_stressed_vowels = [f"{v}{s}" for v in _en_vowels for s in ["0", "1", "2"]]

_en_consonants = [
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M",
    "N", "NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
]

# ============================================================================
# Build complete symbol list
# ============================================================================

SYMBOLS = (
    _special
    + [_space]
    + _punctuation
    + _prosody
    + _lang
    + _zh_initials
    + _zh_toned_finals
    + _en_stressed_vowels
    + _en_consonants
)

# Remove duplicates while preserving order
_seen: set[str] = set()
_unique_symbols: list[str] = []
for s in SYMBOLS:
    if s not in _seen:
        _unique_symbols.append(s)
        _seen.add(s)
SYMBOLS = _unique_symbols

# Lookup tables
symbol_to_id: dict[str, int] = {s: i for i, s in enumerate(SYMBOLS)}
id_to_symbol: dict[int, str] = {i: s for i, s in enumerate(SYMBOLS)}

NUM_SYMBOLS = len(SYMBOLS)
PAD_ID = symbol_to_id[_pad]
BOS_ID = symbol_to_id[_bos]
EOS_ID = symbol_to_id[_eos]
BLANK_ID = symbol_to_id[_blank]
