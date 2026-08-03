# Tutorial2Doc

将教程视频自动转换为结构化图文教程文档的命令行工具。

## 工作流程

```
视频文件 → 音频提取 → 语音转文字 → LLM 步骤分段 → 截图捕获 → 生成 Markdown 文档
```

## 环境要求

- Python 3.11+
- [FFmpeg](https://ffmpeg.org/download.html)（需在 PATH 中可用）

## 安装

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 填入 API Key

# 若使用本地 SenseVoice 转写
pip install funasr
```

## 快速开始

```bash
# 使用 DeepSeek + 本地 SenseVoice（无需 OpenAI Key）
python main.py -i tutorial.mp4 --llm deepseek-v4-pro --transcriber sensevoice --no-resume

# 使用 GPT-4o + Whisper API
python main.py -i tutorial.mp4 --llm gpt-4o
```

## CLI 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-i, --input` | 输入视频文件路径（必填） | - |
| `-o, --output` | 输出目录 | `./output` |
| `-c, --config` | 配置文件路径 | `./config.yaml` |
| `--llm` | LLM 模型名称 | `gpt-4o` |
| `--transcriber` | 转写后端: `whisper-api` / `sensevoice` | `whisper-api` |
| `--language` | 视频语言: `auto` / `zh` / `en` | `auto` |
| `--max-steps` | 最大步骤数 | `15` |
| `--screenshots` | 截图策略: `start` / `scene` / `both` | `both` |
| `--annotate` | 截图添加水印标注 | 关闭 |
| `--no-resume` | 禁用断点续跑，重新处理 | 开启 |
| `-v, --verbose` | 详细日志输出 | 关闭 |
| `--version` | 显示版本号 | - |

## 转写后端对比

| 后端 | 类型 | 中文效果 | 网络 | 说明 |
|------|------|----------|------|------|
| `whisper-api` | 云端 | 良好 | 需要 | OpenAI Whisper API，使用 OpenAI Key |
| `sensevoice` | 本地 | 优秀 | 不需要 | 阿里 FunASR，中文识别优于 Whisper |

## 支持的 LLM

| Provider | 模型 | 说明 |
|----------|------|------|
| OpenAI | `gpt-4o`, `gpt-4o-mini` | 支持 Structured Outputs |
| DeepSeek | `deepseek-chat`, `deepseek-v4-pro` 等 | 自动识别 deepseek 前缀 |

通过 `config.yaml` 或 `--llm` 参数可指定任意兼容 OpenAI API 的模型。

## 环境变量

| 变量 | 说明 |
|------|------|
| `OPENAI_API_KEY` | OpenAI API Key（Whisper API + GPT-4o） |
| `OPENAI_BASE_URL` | 自定义 OpenAI API 端点 |
| `DEEPSEEK_API_KEY` | DeepSeek API Key |

## 输出结构

```
output/视频文件名/
├── README.md              # 生成的图文教程文档
├── screenshots/
│   ├── step_01_01.png
│   ├── step_02_01.png
│   └── ...
└── .cache/                # 中间缓存（断点续跑）
```

## 配置文件

`config.yaml` 支持调整所有处理参数：音频采样率、转写后端、LLM 模型/温度/最大 Token 数、截图策略/格式/场景检测阈值、输出格式等。详见配置文件注释。

## 项目结构

```
├── main.py                     # CLI 入口
├── config.py / config.yaml     # 配置管理
├── pipeline/                   # 核心模块
│   ├── audio_extractor.py      # 音频提取
│   ├── transcriber.py          # 语音转文字
│   ├── step_segmenter.py       # LLM 步骤分段
│   ├── screenshotter.py        # 截图捕获
│   ├── doc_generator.py        # 文档生成
│   └── base.py                 # 基类（缓存/断点续跑）
├── prompts/                    # LLM 提示词模板
├── utils/                      # 工具函数
└── tests/                      # 单元测试
```

## 许可

MIT
