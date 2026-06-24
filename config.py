import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"


@dataclass
class VideoConfig:
    audio_sample_rate: int = 16000
    max_duration_min: int = 120


@dataclass
class TranscriberConfig:
    backend: str = "whisper-api"
    language: str = "auto"
    prompt: str = ""


@dataclass
class SenseVoiceConfig:
    model: str = "iic/SenseVoiceSmall"
    device: str = "cpu"


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.1
    max_tokens: int = 4096
    max_steps: int = 30


@dataclass
class ScreenshotConfig:
    strategy: str = "both"
    scene_threshold: float = 0.3
    max_screenshots_per_step: int = 3
    format: str = "png"
    quality: int = 95
    annotation: bool = False


@dataclass
class OutputConfig:
    format: str = "markdown"
    include_toc: bool = True
    include_timestamps: bool = False


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str = "logs/pipeline.log"


@dataclass
class Config:
    video: VideoConfig = field(default_factory=VideoConfig)
    transcriber: TranscriberConfig = field(default_factory=TranscriberConfig)
    sensevoice: SenseVoiceConfig = field(default_factory=SenseVoiceConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    screenshot: ScreenshotConfig = field(default_factory=ScreenshotConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    deepseek_api_key: Optional[str] = None

    _DEEPSEEK_DEFAULT_BASE = "https://api.deepseek.com/v1"

    def resolve_llm_api_key(self) -> str:
        """Resolve the effective LLM API key."""
        if self.llm.api_key:
            return self.llm.api_key
        if self.llm.provider == "deepseek":
            return self.deepseek_api_key or os.getenv("DEEPSEEK_API_KEY") or (self.openai_api_key or "")
        return self.openai_api_key or ""

    def resolve_llm_base_url(self) -> str:
        """Resolve the effective LLM base URL."""
        if self.llm.base_url:
            return self.llm.base_url
        if self.llm.provider == "deepseek":
            return os.getenv("DEEPSEEK_BASE_URL") or self._DEEPSEEK_DEFAULT_BASE
        return self.openai_base_url or ""

    @classmethod
    def from_yaml(cls, path: Optional[Path] = None) -> "Config":
        path = Path(path) if path else DEFAULT_CONFIG_PATH
        config = cls()

        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

            if "video" in data:
                config.video = VideoConfig(**data["video"])
            if "transcriber" in data:
                config.transcriber = TranscriberConfig(**data["transcriber"])
            if "sensevoice" in data:
                config.sensevoice = SenseVoiceConfig(**data["sensevoice"])
            if "llm" in data:
                config.llm = LLMConfig(**data["llm"])
            if "screenshot" in data:
                config.screenshot = ScreenshotConfig(**data["screenshot"])
            if "output" in data:
                config.output = OutputConfig(**data["output"])
            if "logging" in data:
                config.logging = LoggingConfig(**data["logging"])

        config.openai_api_key = os.getenv("OPENAI_API_KEY")
        config.openai_base_url = os.getenv("OPENAI_BASE_URL")
        config.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

        return config

    @property
    def is_deepseek(self) -> bool:
        """Check if the configured LLM provider is DeepSeek."""
        return self.llm.provider == "deepseek" or (
            self.resolve_llm_base_url() and "deepseek" in self.resolve_llm_base_url()
        )


def load_config(config_path: Optional[str] = None) -> Config:
    return Config.from_yaml(Path(config_path) if config_path else None)
