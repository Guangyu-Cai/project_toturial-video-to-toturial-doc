import json
from unittest.mock import MagicMock

import pytest

from config import Config
from pipeline.step_segmenter import StepSegmenter


SAMPLE_TRANSCRIPT = {
    "language": "zh",
    "duration_sec": 120.0,
    "segments": [
        {"id": 0, "text": "大家好，今天我们来学习 Python 基础", "start_sec": 0.0, "end_sec": 10.0},
        {"id": 1, "text": "首先打开终端", "start_sec": 10.1, "end_sec": 15.0},
        {"id": 2, "text": "输入 python --version 查看版本", "start_sec": 15.1, "end_sec": 25.0},
        {"id": 3, "text": "接下来创建一个新文件", "start_sec": 25.1, "end_sec": 35.0},
    ],
}


class TestStepSegmenter:
    def test_cache_key_consistent(self):
        config = Config()
        config.openai_api_key = "test-key"
        segmenter = StepSegmenter(config)

        key1 = segmenter.cache_key(SAMPLE_TRANSCRIPT)
        key2 = segmenter.cache_key(SAMPLE_TRANSCRIPT)
        assert key1 == key2

    def test_cache_key_different_for_different_input(self):
        config = Config()
        config.openai_api_key = "test-key"
        segmenter = StepSegmenter(config)

        t2 = dict(SAMPLE_TRANSCRIPT)
        t2["segments"] = [{"id": 0, "text": "different", "start_sec": 0, "end_sec": 5}]

        key1 = segmenter.cache_key(SAMPLE_TRANSCRIPT)
        key2 = segmenter.cache_key(t2)
        assert key1 != key2

    def test_validate_truncates_too_many_steps(self):
        config = Config()
        config.openai_api_key = "test-key"
        config.llm.max_steps = 3
        segmenter = StepSegmenter(config)

        result = {
            "title": "测试",
            "steps": [
                {"step_number": i, "title": f"步骤{i}", "start_sec": 0, "end_sec": 10, "summary": "", "key_frames": [5]}
                for i in range(1, 10)
            ],
        }
        segmenter._validate(result)
        assert len(result["steps"]) == 3

    def test_run_calls_openai(self):
        config = Config()
        config.openai_api_key = "test-key"
        segmenter = StepSegmenter(config)

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content=json.dumps({
                "title": "Python 基础教程",
                "steps": [
                    {"step_number": 1, "title": "打开终端", "start_sec": 0, "end_sec": 15, "summary": "打开终端", "key_frames": [5]},
                    {"step_number": 2, "title": "检查版本", "start_sec": 15, "end_sec": 35, "summary": "检查版本", "key_frames": [20]},
                ],
            })))
        ]

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        segmenter._client = mock_client

        result = segmenter.run(SAMPLE_TRANSCRIPT)

        assert result["title"] == "Python 基础教程"
        assert len(result["steps"]) == 2

    def test_parse_json_handles_markdown_code_block(self):
        config = Config()
        config.openai_api_key = "test-key"
        segmenter = StepSegmenter(config)

        raw = '```json\n{"title": "测试", "steps": [{"step_number": 1, "title": "测试步骤", "start_sec": 0, "end_sec": 10, "summary": "测试", "key_frames": [5]}]}\n```'
        result = segmenter._parse_json(raw, needs_extraction=True)

        assert result["title"] == "测试"
        assert len(result["steps"]) == 1

    def test_parse_json_plain(self):
        config = Config()
        config.openai_api_key = "test-key"
        segmenter = StepSegmenter(config)

        raw = '{"title": "测试", "steps": []}'
        result = segmenter._parse_json(raw, needs_extraction=False)

        assert result["title"] == "测试"

    def test_system_prompt_includes_json_schema_for_deepseek(self):
        config = Config()
        config.llm.provider = "deepseek"
        config.llm.model = "deepseek-chat"
        config.deepseek_api_key = "test-key"
        segmenter = StepSegmenter(config)

        prompt = segmenter.system_prompt
        assert "JSON_SCHEMA_INSTRUCTION" not in prompt  # instruction is embedded, not the variable name
        assert '"step_number"' in prompt or "step_number" in prompt


class TestDeepSeekConfig:
    def test_is_deepseek_true_when_provider_is_deepseek(self):
        config = Config()
        config.llm.provider = "deepseek"
        assert config.is_deepseek

    def test_is_deepseek_false_by_default(self):
        config = Config()
        assert not config.is_deepseek

    def test_resolve_llm_api_key_uses_deepseek_key(self):
        config = Config()
        config.llm.provider = "deepseek"
        config.deepseek_api_key = "sk-deepseek-test"
        config.openai_api_key = "sk-openai-test"
        assert config.resolve_llm_api_key() == "sk-deepseek-test"

    def test_resolve_llm_api_key_falls_back_to_openai(self):
        config = Config()
        config.llm.provider = "deepseek"
        config.openai_api_key = "sk-openai-test"
        assert config.resolve_llm_api_key() == "sk-openai-test"

    def test_resolve_llm_base_url_defaults_for_deepseek(self):
        config = Config()
        config.llm.provider = "deepseek"
        assert "deepseek.com" in config.resolve_llm_base_url()
