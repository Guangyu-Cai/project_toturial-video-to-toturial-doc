import json
import re
from pathlib import Path
from typing import Optional

from config import Config
from pipeline.base import PipelineStep


PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "step_segmentation.txt"

STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "step_number": {"type": "integer"},
        "title": {"type": "string", "maxLength": 20},
        "start_sec": {"type": "number"},
        "end_sec": {"type": "number"},
        "summary": {"type": "string", "maxLength": 120},
        "key_frames": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 1,
            "maxItems": 3,
        },
    },
    "required": ["step_number", "title", "start_sec", "end_sec", "summary", "key_frames"],
    "additionalProperties": False,
}

RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "step_segmentation",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "maxLength": 30},
                "steps": {
                    "type": "array",
                    "items": STEP_SCHEMA,
                    "minItems": 1,
                    "maxItems": 30,
                },
            },
            "required": ["title", "steps"],
            "additionalProperties": False,
        },
    },
}

JSON_SCHEMA_INSTRUCTION = """
## 输出格式
严格按照以下 JSON 格式输出，不要输出任何其他内容（不要用 ```json 包裹）：

{
  "title": "教程标题（30字以内）",
  "steps": [
    {
      "step_number": 1,
      "title": "步骤标题（20字以内，动宾结构）",
      "start_sec": 0.0,
      "end_sec": 15.0,
      "summary": "详细描述本步骤的具体操作内容，包括点击什么按钮、输入什么内容、选择哪个选项等（120字以内）",
      "key_frames": [5.0, 10.0]
    }
  ]
}
"""


class StepSegmenter(PipelineStep):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self._client = None
        self._system_prompt: Optional[str] = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            kwargs = {
                "api_key": self.config.resolve_llm_api_key(),
            }
            base_url = self.config.resolve_llm_base_url()
            if base_url:
                kwargs["base_url"] = base_url
            self._client = OpenAI(**kwargs)
        return self._client

    @property
    def system_prompt(self) -> str:
        if self._system_prompt is None:
            if PROMPT_PATH.exists():
                self._system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
            else:
                self._system_prompt = "你是一个技术教程结构化分析专家。"
        return self._system_prompt

    def run(self, transcript: dict) -> dict:
        segments = transcript.get("segments", [])
        if not segments:
            raise ValueError("转录结果中没有段落数据")

        total_duration = transcript.get("duration_sec", 0)
        self.log().info(f"LLM 步骤分段 ({self.config.llm.provider}): {len(segments)} 个转录段落")

        # Merge adjacent short segments to keep input under control
        if len(segments) > 30:
            segments = self._compact_segments(segments, target=25)
            self.log().info(f"段落压缩至 {len(segments)} 个")

        user_input = json.dumps(segments, ensure_ascii=False)

        kwargs = {
            "model": self.config.llm.model,
            "temperature": self.config.llm.temperature,
            "max_tokens": self.config.llm.max_tokens,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_input},
            ],
        }

        if not self.config.is_deepseek:
            kwargs["response_format"] = RESPONSE_SCHEMA

        response = self.client.chat.completions.create(**kwargs)

        raw_content = response.choices[0].message.content
        finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
        if not raw_content:
            raise ValueError(
                f"LLM returned empty response (finish_reason={finish_reason})"
            )
        if finish_reason == "length":
            self.log().warning("LLM 因 max_tokens 限制被截断")
        result = self._parse_json(raw_content, needs_extraction=True)
        self._validate(result)
        self.log().info(f"分段完成: {len(result['steps'])} 个步骤, 标题: {result['title']}")
        return result

    @staticmethod
    def _compact_segments(segments: list[dict], target: int = 25) -> list[dict]:
        """Merge adjacent short segments to reduce count to ~target."""
        if len(segments) <= target:
            return segments
        # Merge every N segments
        n = max(2, len(segments) // target)
        merged = []
        for i in range(0, len(segments), n):
            group = segments[i : i + n]
            merged.append({
                "id": len(merged),
                "text": " ".join(g["text"] for g in group),
                "start_sec": group[0]["start_sec"],
                "end_sec": group[-1]["end_sec"],
            })
        return merged

    def cache_key(self, input_data: dict) -> str:
        segments_json = json.dumps(input_data.get("segments", []), sort_keys=True, ensure_ascii=False)
        return self._hash_input(segments_json)

    def _parse_json(self, raw: str, needs_extraction: bool = False) -> dict:
        """Parse JSON from LLM response, handling markdown code blocks if present."""
        if not raw or not raw.strip():
            raise ValueError("LLM 返回内容为空")
        if needs_extraction:
            # Try to extract from code block first
            match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, re.DOTALL)
            if match:
                raw = match.group(1)
            # Also try to find JSON object directly (some models wrap in text)
            else:
                match = re.search(r"\{[\s\S]*\}", raw)
                if match:
                    raw = match.group(0)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            self.log().error(f"JSON 解析失败，原始内容前 500 字符: {str(raw)[:500]}")
            raise

    def _validate(self, result: dict) -> None:
        if "title" not in result:
            raise ValueError("LLM 返回结果缺少 'title' 字段")
        if "steps" not in result:
            raise ValueError("LLM 返回结果缺少 'steps' 字段")
        max_steps = self.config.llm.max_steps
        if len(result["steps"]) > max_steps:
            result["steps"] = result["steps"][:max_steps]
            self.log().warning(f"步骤数超过上限，已截断至 {max_steps} 步")
        for i, step in enumerate(result["steps"]):
            step.setdefault("step_number", i + 1)
            step.setdefault("key_frames", [step.get("start_sec", 0)])
