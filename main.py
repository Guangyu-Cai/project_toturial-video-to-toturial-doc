#!/usr/bin/env python3
"""Tutorial2Doc — 将教程视频自动转换为结构化图文教程文档。"""

import sys
from pathlib import Path

import click

from config import load_config
from pipeline.audio_extractor import AudioExtractor
from pipeline.transcriber import Transcriber
from pipeline.step_segmenter import StepSegmenter
from pipeline.screenshotter import Screenshotter
from pipeline.doc_generator import DocGenerator
from utils.ffmpeg import check_ffmpeg, get_video_duration
from utils.logger import setup_logger

CONTEXT_SETTINGS = dict(help_option_names=["-h", "--help"])


@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-i", "--input", "input_path",
    required=True,
    type=click.Path(exists=True),
    help="输入视频文件路径",
)
@click.option(
    "-o", "--output", "output_dir",
    default="./output",
    type=click.Path(),
    help="输出目录 (默认: ./output)",
)
@click.option(
    "-c", "--config", "config_path",
    default=None,
    type=click.Path(exists=True),
    help="配置文件路径 (默认: ./config.yaml)",
)
@click.option(
    "--transcriber",
    default=None,
    type=click.Choice(["whisper-api", "sensevoice"]),
    help="语音识别后端",
)
@click.option(
    "--llm",
    default=None,
    type=str,
    help="LLM 模型名称 (如: gpt-4o, deepseek-chat, deepseek-v4-pro)",
)
@click.option(
    "--language",
    default=None,
    type=click.Choice(["auto", "zh", "en"]),
    help="视频语言",
)
@click.option(
    "--max-steps",
    default=None,
    type=int,
    help="最大步骤数 (默认: 30)",
)
@click.option(
    "--screenshots",
    default=None,
    type=click.Choice(["start", "scene", "both"]),
    help="截图策略",
)
@click.option(
    "--annotate/--no-annotate",
    default=None,
    help="是否对截图添加标注",
)
@click.option(
    "--resume/--no-resume",
    default=True,
    help="从上次中断处继续 (默认: 开启)",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="详细日志输出",
)
@click.version_option(version="0.1.0", prog_name="tutorial2doc")
def main(
    input_path: str,
    output_dir: str,
    config_path: str | None,
    transcriber: str | None,
    llm: str | None,
    language: str | None,
    max_steps: int | None,
    screenshots: str | None,
    annotate: bool | None,
    resume: bool,
    verbose: bool,
):
    config = load_config(config_path)

    if transcriber:
        config.transcriber.backend = transcriber
    if llm:
        config.llm.model = llm
        if llm.startswith("deepseek"):
            config.llm.provider = "deepseek"
    if language:
        config.transcriber.language = language
    if max_steps:
        config.llm.max_steps = max_steps
    if screenshots:
        config.screenshot.strategy = screenshots
    if annotate is not None:
        config.screenshot.annotation = annotate
    if verbose:
        config.logging.level = "DEBUG"

    log = setup_logger("tutorial2doc", config.logging.level, config.logging.file)
    log.info("Tutorial2Doc v0.1.0 启动")

    if not check_ffmpeg():
        log.error("FFmpeg 未安装或不在 PATH 中。请先安装 FFmpeg。")
        log.error("下载地址: https://ffmpeg.org/download.html")
        sys.exit(1)

    output_path = Path(output_dir).resolve()
    video_path = Path(input_path).resolve()
    video_name = video_path.stem

    video_output_dir = output_path / video_name
    video_output_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"输入视频: {video_path}")
    log.info(f"输出目录: {video_output_dir}")

    duration = get_video_duration(video_path)
    log.info(f"视频时长: {duration:.0f} 秒")

    if duration > config.video.max_duration_min * 60:
        log.warning(
            f"视频时长 ({duration / 60:.1f} 分钟) 超过配置上限 "
            f"({config.video.max_duration_min} 分钟)，处理可能较慢"
        )

    cache_dir = video_output_dir / ".cache"
    if not resume:
        import shutil
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            log.info("已清除缓存")

    try:
        extractor = AudioExtractor(config)
        extractor.cache_dir = cache_dir
        audio_path = extractor.execute(str(video_path))
        log.info(f"[1/5] 音频提取完成: {audio_path}")

        transcriber_inst = Transcriber.create(config)
        transcriber_inst.cache_dir = cache_dir
        transcript = transcriber_inst.execute(audio_path)
        log.info(f"[2/5] 语音转文字完成: {len(transcript['segments'])} 个段落")

        segmenter = StepSegmenter(config)
        segmenter.cache_dir = cache_dir
        steps = segmenter.execute(transcript)
        log.info(f"[3/5] 步骤分段完成: {len(steps['steps'])} 个步骤 — {steps['title']}")

        screenshotter = Screenshotter(config)
        screenshotter.cache_dir = cache_dir
        screenshots_data = screenshotter.execute({
            "video_path": str(video_path),
            "steps": steps["steps"],
            "output_dir": str(video_output_dir),
        })
        log.info(f"[4/5] 截图捕获完成: {len(screenshots_data)} 张截图")

        generator = DocGenerator(config)
        generator.cache_dir = cache_dir
        doc_path = generator.execute({
            "title": steps.get("title", "教程"),
            "steps": steps["steps"],
            "screenshots": screenshots_data,
            "duration_sec": transcript.get("duration_sec", duration),
            "output_dir": str(video_output_dir),
        })
        log.info(f"[5/5] 文档生成完成")

        click.echo()
        click.secho("=" * 50, fg="green")
        click.secho("  处理完成!", fg="green", bold=True)
        click.secho("=" * 50, fg="green")
        click.echo(f"  文档: {doc_path}")
        click.echo(f"  截图: {video_output_dir / 'screenshots'}")
        click.echo(f"  步骤: {len(steps['steps'])} 个")
        click.echo(f"  标题: {steps['title']}")

    except Exception as e:
        log.error(f"处理失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
