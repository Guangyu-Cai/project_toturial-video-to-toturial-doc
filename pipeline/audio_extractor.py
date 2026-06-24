import tempfile
from pathlib import Path

from config import Config
from pipeline.base import PipelineStep
from utils.ffmpeg import require_ffmpeg, run_ffmpeg


class AudioExtractor(PipelineStep):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

    def run(self, video_path: str) -> str:
        require_ffmpeg()
        video = Path(video_path)
        if not video.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        audio_path = video.with_suffix(".mp3")
        sample_rate = self.config.video.audio_sample_rate

        self.log().info(f"提取音频: {video.name} -> {audio_path.name}")
        run_ffmpeg(
            [
                "-i", str(video),
                "-vn",
                "-ar", str(sample_rate),
                "-ac", "1",
                "-b:a", "64k",
                "-q:a", "0",
                str(audio_path),
            ],
            description=f"从 {video.name} 提取音频",
        )
        self.log().info(f"音频提取完成: {audio_path}")
        return str(audio_path)

    def cache_key(self, input_data: str) -> str:
        video_path = Path(input_data)
        stat = video_path.stat()
        raw = f"{video_path.name}_{stat.st_size}_{stat.st_mtime}"
        return self._hash_input(raw)
