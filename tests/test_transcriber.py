import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from config import Config
from pipeline.transcriber import (
    Transcriber,
    WhisperAPITranscriber,
    SenseVoiceTranscriber,
)


class TestWhisperAPITranscriber:
    def test_cache_key_uses_file_stat(self, tmp_path):
        config = Config()
        config.openai_api_key = "test-key"
        transcriber = WhisperAPITranscriber(config)

        audio = tmp_path / "test.mp3"
        audio.write_text("fake audio")

        key1 = transcriber.cache_key(str(audio))
        key2 = transcriber.cache_key(str(audio))
        assert key1 == key2

    def test_normalize_creates_correct_structure(self):
        config = Config()
        config.openai_api_key = "test-key"
        transcriber = WhisperAPITranscriber(config)

        mock_seg1 = MagicMock()
        mock_seg1.text = "  hello world  "
        mock_seg1.start = 0.0
        mock_seg1.end = 2.5

        mock_seg2 = MagicMock()
        mock_seg2.text = "next step"
        mock_seg2.start = 2.5
        mock_seg2.end = 5.0

        mock_response = MagicMock()
        mock_response.segments = [mock_seg1, mock_seg2]
        mock_response.language = "en"

        result = transcriber._normalize(mock_response, Path("test.mp3"))

        assert result["language"] == "en"
        assert result["duration_sec"] == 5.0
        assert len(result["segments"]) == 2
        assert result["segments"][0]["text"] == "hello world"
        assert result["segments"][0]["start_sec"] == 0.0
        assert result["segments"][0]["end_sec"] == 2.5


class TestSenseVoiceTranscriber:
    @patch("funasr.utils.postprocess_utils.rich_transcription_postprocess", lambda x: x)
    def test_normalize_converts_ms_to_seconds(self):
        config = Config()
        transcriber = SenseVoiceTranscriber(config)

        raw = [
            {"sentence_info": [
                {"sentence": "大家好，今天我们来学习", "start": 0, "end": 3200},
                {"sentence": "首先打开终端", "start": 3200, "end": 6500},
            ]},
        ]
        segments = transcriber._normalize(raw)

        assert len(segments) == 2
        assert segments[0]["text"] == "大家好，今天我们来学习"
        assert segments[0]["start_sec"] == 0.0
        assert segments[0]["end_sec"] == 3.2
        assert segments[1]["start_sec"] == 3.2
        assert segments[1]["end_sec"] == 6.5

    @patch("funasr.utils.postprocess_utils.rich_transcription_postprocess", lambda x: x)
    def test_normalize_skips_empty_text(self):
        config = Config()
        transcriber = SenseVoiceTranscriber(config)

        raw = [
            {"sentence_info": [
                {"sentence": "hello", "start": 0, "end": 1000},
                {"sentence": "", "start": 1000, "end": 2000},
                {"sentence": "world", "start": 2000, "end": 3000},
            ]},
        ]
        segments = transcriber._normalize(raw)

        assert len(segments) == 2
        assert segments[0]["text"] == "hello"
        assert segments[1]["text"] == "world"

    @patch("funasr.utils.postprocess_utils.rich_transcription_postprocess", lambda x: x)
    def test_normalize_flat_text(self):
        config = Config()
        transcriber = SenseVoiceTranscriber(config)

        raw = [
            {"text": "flat text"},
        ]
        segments = transcriber._normalize(raw)

        assert len(segments) == 1
        assert segments[0]["text"] == "flat text"
        assert segments[0]["start_sec"] == 0.0
        assert segments[0]["end_sec"] == 1.0

    @patch("funasr.utils.postprocess_utils.rich_transcription_postprocess", lambda x: x)
    def test_normalize_splits_on_tag_boundaries(self):
        config = Config()
        transcriber = SenseVoiceTranscriber(config)

        raw = [
            {"text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>第一段<|zh|><|NEUTRAL|><|Speech|><|withitn|>第二段"},
        ]
        segments = transcriber._normalize(raw)

        assert len(segments) == 2
        assert segments[0]["text"] == "第一段"
        assert segments[1]["text"] == "第二段"
        # Fractional timestamps: first segment from 0 to ~0.5, second from ~0.5 to 1.0
        assert segments[0]["start_sec"] == 0.0
        assert segments[1]["end_sec"] == 1.0


class TestTranscriberFactory:
    def test_create_whisper_api_by_default(self):
        config = Config()
        config.openai_api_key = "test-key"
        transcriber = Transcriber.create(config)
        assert isinstance(transcriber, WhisperAPITranscriber)

    def test_create_sensevoice(self):
        config = Config()
        config.transcriber.backend = "sensevoice"

        with patch.object(SenseVoiceTranscriber, "_load_model", return_value=None):
            transcriber = Transcriber.create(config)
            assert isinstance(transcriber, SenseVoiceTranscriber)
