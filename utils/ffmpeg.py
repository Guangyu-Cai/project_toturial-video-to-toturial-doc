import subprocess
import shutil
from pathlib import Path
from typing import Optional


def check_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def require_ffmpeg() -> None:
    if not check_ffmpeg():
        raise RuntimeError(
            "FFmpeg 未安装或不在 PATH 中。请安装 FFmpeg (https://ffmpeg.org/download.html) "
            "并确保 ffmpeg 命令可用。"
        )


def get_video_duration(video_path: Path) -> float:
    require_ffmpeg()
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-f", "null", "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    for line in result.stderr.split("\n"):
        if "Duration" in line:
            # Format: Duration: HH:MM:SS.ms
            time_str = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = time_str.split(":")
            return float(h) * 3600 + float(m) * 60 + float(s)
    return 0.0


def run_ffmpeg(args: list[str], description: str = "") -> None:
    require_ffmpeg()
    cmd = ["ffmpeg", "-y"] + args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        context = f" ({description})" if description else ""
        raise RuntimeError(f"FFmpeg 命令执行失败{context}:\n{result.stderr}")
    return result
