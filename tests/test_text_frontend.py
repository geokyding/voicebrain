"""Tests for text frontend and phoneme processing."""

import torch


class TestSymbols:
    """Test phoneme symbol table."""

    def test_symbols_unique(self):
        from voiceforge.text.symbols import SYMBOLS

        assert len(SYMBOLS) == len(set(SYMBOLS))

    def test_special_tokens_exist(self):
        from voiceforge.text.symbols import BLANK_ID, BOS_ID, EOS_ID, PAD_ID, symbol_to_id

        assert "<pad>" in symbol_to_id
        assert "<blank>" in symbol_to_id
        assert PAD_ID == 0

    def test_bidirectional_mapping(self):
        from voiceforge.text.symbols import id_to_symbol, symbol_to_id

        for sym, idx in symbol_to_id.items():
            assert id_to_symbol[idx] == sym

    def test_chinese_phonemes_present(self):
        from voiceforge.text.symbols import symbol_to_id

        # Check some Chinese initials
        assert "zh" in symbol_to_id
        assert "ch" in symbol_to_id
        assert "sh" in symbol_to_id
        # Check toned finals
        assert "a1" in symbol_to_id
        assert "e4" in symbol_to_id

    def test_english_phonemes_present(self):
        from voiceforge.text.symbols import symbol_to_id

        # Check some ARPAbet phonemes
        assert "AA0" in symbol_to_id
        assert "AH1" in symbol_to_id
        assert "TH" in symbol_to_id


class TestCleaners:
    """Test text cleaning functions."""

    def test_basic_cleaners(self):
        from voiceforge.text.cleaners import basic_cleaners

        assert basic_cleaners("  hello   world  ") == "hello world"

    def test_normalize_punctuation(self):
        from voiceforge.text.cleaners import normalize_punctuation

        assert normalize_punctuation("\u4f60\u597d\uff0c\u4e16\u754c\uff01") == "\u4f60\u597d,\u4e16\u754c!"

    def test_clean_chinese(self):
        from voiceforge.text.cleaners import clean_chinese

        result = clean_chinese("\u4f60\u597d\uff0c\u4e16\u754c\uff01")
        assert "," in result  # Full-width comma -> half-width

    def test_clean_english(self):
        from voiceforge.text.cleaners import clean_english

        result = clean_english("Hello World!")
        assert result == "hello world!"


class TestMixLingual:
    """Test mixed-language text processing."""

    def test_detect_chinese(self):
        from voiceforge.text.mix_lingual import detect_language

        assert detect_language("\u4f60\u597d\u4e16\u754c") == "zh"

    def test_detect_english(self):
        from voiceforge.text.mix_lingual import detect_language

        assert detect_language("Hello world") == "en"

    def test_detect_mixed(self):
        from voiceforge.text.mix_lingual import detect_language

        assert detect_language("\u4eca\u5929\u5929\u6c14nice") == "mixed"

    def test_segment_text(self):
        from voiceforge.text.mix_lingual import Lang, segment_text

        segments = segment_text("\u4f60\u597dhello")
        assert len(segments) >= 2
        assert segments[0].lang == Lang.ZH
        assert segments[1].lang == Lang.EN

    def test_segment_with_numbers(self):
        from voiceforge.text.mix_lingual import Lang, segment_text

        segments = segment_text("\u6e29\u5ea623\u5ea6")
        # Should have: \u6e29\u5ea6(ZH), 23(NUM), \u5ea6(ZH)
        assert any(s.lang == Lang.NUMBER for s in segments)


class TestTextFrontend:
    """Test unified text frontend."""

    def test_chinese_text(self):
        from voiceforge.text.frontend import TextFrontend

        frontend = TextFrontend(language="zh", add_blank=False)
        ids = frontend("\u4f60\u597d")
        assert isinstance(ids, torch.Tensor)
        assert ids.dim() == 1
        assert len(ids) > 0

    def test_add_blank(self):
        from voiceforge.text.frontend import TextFrontend

        frontend_no_blank = TextFrontend(language="zh", add_blank=False)
        frontend_blank = TextFrontend(language="zh", add_blank=True)

        ids_no = frontend_no_blank("\u4f60\u597d")
        ids_yes = frontend_blank("\u4f60\u597d")

        # With blanks, length should be 2*n+1
        assert len(ids_yes) == 2 * len(ids_no) + 1

    def test_language_detection(self):
        from voiceforge.text.frontend import TextFrontend

        frontend = TextFrontend(language="auto")
        assert frontend.detect_language("\u4f60\u597d") == "zh"
        assert frontend.detect_language("hello") == "en"
        assert frontend.detect_language("\u4f60\u597dhello") == "mixed"
