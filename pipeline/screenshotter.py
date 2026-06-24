import json
import subprocess
from pathlib import Path
from typing import Optional

from config import Config
from pipeline.base import PipelineStep
from utils.ffmpeg import require_ffmpeg, run_ffmpeg
from utils.image import add_watermark


class Screenshotter(PipelineStep):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

    def run(self, input_data: dict) -> list[dict]:
        require_ffmpeg()
        video_path = Path(input_data["video_path"])
        steps = input_data["steps"]
        output_dir = Path(input_data["output_dir"]) / "screenshots"
        output_dir.mkdir(parents=True, exist_ok=True)

        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        strategy = self.config.screenshot.strategy
        fmt = self.config.screenshot.format
        max_per_step = self.config.screenshot.max_screenshots_per_step

        self.log().info(f"截图捕获: {len(steps)} 个步骤, 策略: {strategy}")

        screenshots = []
        for step in steps:
            step_num = step["step_number"]
            step_screenshots = []

            if strategy == "start":
                time_points = self._get_start_frames(step)
            elif strategy == "scene":
                time_points = self._detect_scene_frames(video_path, step)
            else:
                start_frames = self._get_start_frames(step)
                scene_frames = self._detect_scene_frames(video_path, step)
                time_points = self._merge_frames(start_frames + scene_frames, max_per_step)

            for j, tp in enumerate(time_points[:max_per_step]):
                filename = f"step_{step_num:02d}_{j + 1:02d}.{fmt}"
                output_path = output_dir / filename
                self._capture_frame(video_path, tp, output_path)

                if self.config.screenshot.annotation:
                    watermarked = output_dir / f"step_{step_num:02d}_{j + 1:02d}_annotated.{fmt}"
                    add_watermark(
                        output_path,
                        f"Step {step_num}",
                        watermarked,
                        position="top-left",
                    )

                step_screenshots.append({
                    "step_number": step_num,
                    "time_sec": tp,
                    "path": str(output_path),
                    "relative_path": f"./screenshots/{output_path.name}",
                })

            screenshots.extend(step_screenshots)
            self.log().info(
                f"  步骤 {step_num}: {len(step_screenshots)} 张截图"
            )

        self.log().info(f"截图完成: 共 {len(screenshots)} 张")
        return screenshots

    def cache_key(self, input_data: dict) -> str:
        video_path = Path(input_data["video_path"])
        stat = video_path.stat()
        steps_json = json.dumps(input_data.get("steps", []), sort_keys=True, ensure_ascii=False)
        raw = f"{video_path.name}_{stat.st_size}_{stat.st_mtime}_{steps_json}"
        return self._hash_input(raw)

    def _get_start_frames(self, step: dict) -> list[float]:
        key_frames = step.get("key_frames", [])
        if key_frames:
            return key_frames
        return [step["start_sec"]]

    def _detect_scene_frames(self, video_path: Path, step: dict) -> list[float]:
        threshold = self.config.screenshot.scene_threshold
        start = step["start_sec"]
        end = step["end_sec"]

        if end - start < 2:
            return [(start + end) / 2]

        try:
            result = run_ffmpeg(
                [
                    "-ss", str(start),
                    "-to", str(end - start),
                    "-i", str(video_path),
                    "-vf", f"select='gt(scene,{threshold})',showinfo",
                    "-vsync", "vfr",
                    "-f", "null",
                    "-",
                ],
                description=f"场景检测 步骤 {step['step_number']}",
            )
            times = []
            for line in result.stderr.split("\n"):
                if "pts_time:" in line:
                    pts_str = line.split("pts_time:")[1].split()[0]
                    times.append(float(pts_str) + start)
            return times[:self.config.screenshot.max_screenshots_per_step] if times else [(start + end) / 2]
        except RuntimeError:
            return [(start + end) / 2]

    def _merge_frames(self, frames: list[float], max_count: int) -> list[float]:
        if not frames:
            return []
        unique = sorted(set(frames))
        if len(unique) <= max_count:
            return unique
        step = (len(unique) - 1) / (max_count - 1) if max_count > 1 else 1
        return [unique[round(i * step)] for i in range(max_count)]

    def _capture_frame(self, video_path: Path, time_sec: float, output_path: Path) -> None:
        run_ffmpeg(
            [
                "-ss", str(time_sec),
                "-i", str(video_path),
                "-vframes", "1",
                "-q:v", "2",
                str(output_path),
            ],
            description=f"截图 {output_path.name} @ {time_sec:.1f}s",
        )
