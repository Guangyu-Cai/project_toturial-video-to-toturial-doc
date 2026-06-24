import re
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path

from config import Config
from pipeline.base import PipelineStep


class Transcriber(PipelineStep, ABC):
    @abstractmethod
    def transcribe(self, audio_path: str) -> dict: ...

    def run(self, audio_path: str) -> dict:
        return self.transcribe(audio_path)

    def cache_key(self, input_data: str) -> str:
        audio_path = Path(input_data)
        stat = audio_path.stat()
        raw = f"{audio_path.name}_{stat.st_size}_{stat.st_mtime}"
        return self._hash_input(raw)

    @staticmethod
    def create(config: Config) -> "Transcriber":
        backend = config.transcriber.backend
        if backend == "sensevoice":
            return SenseVoiceTranscriber(config)
        return WhisperAPITranscriber(config)


class WhisperAPITranscriber(Transcriber):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            kwargs = {"api_key": self.config.openai_api_key}
            if self.config.openai_base_url:
                kwargs["base_url"] = self.config.openai_base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def transcribe(self, audio_path: str) -> dict:
        self.log().info(f"Whisper API 转写: {audio_path}")
        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        language = self.config.transcriber.language
        kwargs = {
            "model": "whisper-1",
            "file": open(audio_path, "rb"),
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment"],
        }
        if language and language != "auto":
            kwargs["language"] = language
        if self.config.transcriber.prompt:
            kwargs["prompt"] = self.config.transcriber.prompt

        try:
            response = self.client.audio.transcriptions.create(**kwargs)
            result = self._normalize(response, audio_path)
            self.log().info(f"转写完成: {len(result['segments'])} 个段落")
            return result
        finally:
            kwargs["file"].close()

    def _normalize(self, response, audio_path: Path) -> dict:
        segments = []
        for i, seg in enumerate(response.segments):
            segments.append({
                "id": i,
                "text": seg.text.strip(),
                "start_sec": round(seg.start, 2),
                "end_sec": round(seg.end, 2),
            })

        return {
            "language": getattr(response, "language", "unknown"),
            "duration_sec": round(segments[-1]["end_sec"], 2) if segments else 0,
            "segments": segments,
        }


class SenseVoiceTranscriber(Transcriber):
    # SenseVoice marks VAD boundaries with 4 consecutive tags:
    # <|lang|><|emotion|><|event|><|itn|>
    _TAG_BOUNDARY = re.compile(
        r"<\|[^|]+\|><\|[^|]+\|><\|[^|]+\|><\|[^|]+\|>"
    )

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self._model = None

    def _load_model(self):
        if self._model is None:
            from funasr import AutoModel

            sv_config = self.config.sensevoice
            self.log().info(f"加载 SenseVoice 模型: {sv_config.model}")
            self._model = AutoModel(
                model=sv_config.model,
                vad_model="fsmn-vad",
                trust_remote_code=True,
                device=sv_config.device,
            )
        return self._model

    def transcribe(self, audio_path: str) -> dict:
        self.log().info(f"SenseVoice 转写: {audio_path}")
        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        model = self._load_model()

        language = self.config.transcriber.language
        if language == "auto":
            language = "zh"

        result = model.generate(
            input=str(audio_file),
            language=language,
            use_itn=True,
        )

        segments = self._normalize(result)
        if segments:
            self._apply_duration(segments, str(audio_file))

        language_code = "zh" if language == "zh" else "en"
        self.log().info(f"转写完成: {len(segments)} 个段落")
        return {
            "language": language_code,
            "duration_sec": round(segments[-1]["end_sec"], 2) if segments else 0,
            "segments": segments,
        }

    def _apply_duration(self, segments: list[dict], audio_path: str) -> None:
        """Scale fractional timestamps by actual audio duration."""
        audio_dur = self._get_audio_duration(audio_path)
        if audio_dur <= 0:
            return
        for seg in segments:
            seg["start_sec"] = round(seg["start_sec"] * audio_dur, 2)
            seg["end_sec"] = round(seg["end_sec"] * audio_dur, 2)

    @staticmethod
    def _get_audio_duration(audio_path: str) -> float:
        result = subprocess.run(
            ["ffmpeg", "-i", audio_path, "-f", "null", "-"],
            capture_output=True, text=True,
        )
        for line in result.stderr.split("\n"):
            if "Duration" in line:
                time_str = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = time_str.split(":")
                return float(h) * 3600 + float(m) * 60 + float(s)
        return 0.0

    def _normalize(self, result: list) -> list[dict]:
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        segments = []
        for item in result or []:
            raw_text = item.get("text", "")
            if not raw_text:
                continue

            # Split on VAD segment boundary tag sequences
            parts = self._TAG_BOUNDARY.split(raw_text)
            parts = [p.strip() for p in parts if p.strip()]
            if not parts:
                continue

            total_len = sum(len(p) for p in parts)
            if total_len <= 0:
                continue

            char_pos = 0
            for part in parts:
                clean = rich_transcription_postprocess(part).strip()
                if not clean:
                    continue
                part_len = len(part)
                segments.append({
                    "id": len(segments),
                    "text": clean,
                    "start_sec": round(char_pos / total_len, 6),
                    "end_sec": round((char_pos + part_len) / total_len, 6),
                })
                char_pos += part_len

        return segments
