import json
from pathlib import Path

from config import Config
from pipeline.base import PipelineStep


class DocGenerator(PipelineStep):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

    def run(self, input_data: dict) -> str:
        step_list = input_data["steps"]
        screenshots = input_data.get("screenshots", [])
        output_dir = Path(input_data["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        title = input_data.get("title", "教程文档")
        duration = input_data.get("duration_sec", 0)

        self.log().info(f"生成文档: {title} ({len(step_list)} 步骤)")

        md_content = self._build_markdown(
            title=title,
            steps=step_list,
            screenshots=screenshots,
            duration=duration,
        )

        output_path = output_dir / "README.md"
        output_path.write_text(md_content, encoding="utf-8")

        self.log().info(f"文档已生成: {output_path}")
        return str(output_path)

    def cache_key(self, input_data: dict) -> str:
        raw = json.dumps(input_data, sort_keys=True, ensure_ascii=False)
        return self._hash_input(raw)

    def _build_markdown(
        self,
        title: str,
        steps: list[dict],
        screenshots: list[dict],
        duration: float,
    ) -> str:
        lines = []
        lines.append(f"# {title}")
        lines.append("")

        duration_str = self._format_duration(duration)
        lines.append(f"> 本教程由 Tutorial2Doc 自动生成 | 视频时长: {duration_str}")
        lines.append("")

        if self.config.output.include_toc:
            lines.append("## 目录")
            lines.append("")
            for step in steps:
                sn = step["step_number"]
                st = step["title"]
                anchor = self._make_anchor(f"步骤{sn}: {st}")
                lines.append(f"- [步骤{sn}: {st}](#{anchor})")
            lines.append("")
            lines.append("---")
            lines.append("")

        screenshot_map = {}
        for s in screenshots:
            sn = s.get("step_number", 0)
            if sn not in screenshot_map:
                screenshot_map[sn] = []
            screenshot_map[sn].append(s)

        for step in steps:
            sn = step["step_number"]
            st = step["title"]
            summary = step.get("summary", "")

            lines.append(f"## 步骤{sn}: {st}")
            lines.append("")

            if self.config.output.include_timestamps:
                start = self._format_time(step.get("start_sec", 0))
                end = self._format_time(step.get("end_sec", 0))
                lines.append(f"> 时间: {start} - {end}")
                lines.append("")

            step_screenshots = screenshot_map.get(sn, [])
            for ss in step_screenshots:
                rel_path = ss.get("relative_path", "")
                alt = f"步骤{sn}截图"
                lines.append(f"![{alt}]({rel_path})")
                lines.append("")

            if summary:
                lines.append(f"> {summary}")
                lines.append("")

            lines.append("---")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    @staticmethod
    def _format_time(seconds: float) -> str:
        m, s = divmod(int(seconds), 60)
        return f"{m}:{s:02d}"

    @staticmethod
    def _make_anchor(text: str) -> str:
        return text.lower().replace(" ", "-").replace(":", "")
