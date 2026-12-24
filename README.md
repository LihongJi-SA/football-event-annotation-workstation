# Football Event Annotation Workstation

基于 PySide6 的足球比赛事件人工标注桌面应用，支持视频回放、比赛时钟、版本化事件模板、SQLite 持久化、检测结果叠加与拖拽填充、CSV/JSON 导入导出，以及可选的比赛自动检测处理管线。

- 仓库：https://github.com/LihongJi-SA/football-event-annotation-workstation
- 完整技术说明：`项目详细介绍.md`
- 开发/维护约定：`CLAUDE.md`

---

## 1. 新设备部署概览

在一台全新的电脑上部署只需要完成以下步骤：

1. 安装 Git、`uv`、FFmpeg（仅完整处理比赛时需要）
2. 克隆仓库
3. 同步桌面应用环境
4. 需要自动处理比赛时，再同步推理管线环境并放入模型权重
5. 启动应用

> **模型权重文件不随本仓库上传**（`.gitignore` 已忽略 `src/pipeline/weights/`）。新设备必须从旧设备备份或团队内部文件拷贝这四个权重文件，否则比赛处理功能不可用；但手工标注、加载已有检测 JSON、导入导出等桌面功能仍可正常使用。

如果新设备只做**手工标注或查看已有检测结果**，可以完全跳过推理管线环境、模型权重和 FFmpeg，使用 `--no-infer 1` 模式启动。

---

## 2. 环境要求

### 必需

- **Git**
- **uv**：用于自动安装 Python 3.13 和项目依赖
  - 安装说明：https://docs.astral.sh/uv/getting-started/installation/
- **Python 3.13**：不需要手动安装，`uv sync` 会根据 `.python-version` 自动准备

### 完整比赛处理功能额外需要

- **FFmpeg 和 ffprobe**：必须在 `PATH` 中，或通过环境变量指定路径
- **模型权重文件**：见下方“模型权重”章节
- **GPU（推荐）**：推理管线默认使用 PyTorch CUDA 13.2（`pytorch-cu132`）索引；没有 CUDA/MPS 时推理会回退到 CPU，但速度明显较慢，需确保管线环境中的 PyTorch 可用

检查 FFmpeg：

```bash
ffmpeg -version
ffprobe -version
```

---

## 3. 获取代码并安装应用环境

```bash
git clone https://github.com/LihongJi-SA/football-event-annotation-workstation.git
cd football-event-annotation-workstation
```

安装桌面应用环境（根目录 `.venv`，Python 3.13）：

```bash
uv sync
```

---

## 4. 推理管线环境与模型权重（完整功能需要）

### 4.1 同步推理管线环境

推理管线拥有独立环境 `src/pipeline/.venv`，不会污染桌面应用环境：

```bash
uv sync --project src/pipeline
```

默认使用的管线 Python：

- Windows：`src/pipeline/.venv/Scripts/python.exe`
- macOS / Linux：`src/pipeline/.venv/bin/python`

### 4.2 放入模型权重

仓库不包含以下大文件。请从旧设备备份或团队内部位置拷贝到：

```text
src/pipeline/weights/
```

需要以下四个文件：

| 文件名 | 用途 |
| --- | --- |
| `detector_medium.pt` | GPU 目标检测模型 |
| `detector_medium.onnx` | CPU/CUDA ONNX Runtime 目标检测模型 |
| `keypoints_main.pth` | 球场关键点 HRNet 模型 |
| `osnet_x0_25_msmt17.pt` | BotSort 重识别模型 |

示例目录：

```text
src/pipeline/weights/
├── detector_medium.onnx
├── detector_medium.pt
├── keypoints_main.pth
└── osnet_x0_25_msmt17.pt
```

> 缺少权重时，**Match Queue / Process Match** 会失败；这不影响手工标注功能。

### 4.3 配置 FFmpeg（如有需要）

如果 `ffmpeg`/`ffprobe` 没有加入 `PATH`：

Windows PowerShell：

```powershell
$env:FOOTBALL_FFMPEG = "C:\ffmpeg\bin\ffmpeg.exe"
$env:FOOTBALL_FFPROBE = "C:\ffmpeg\bin\ffprobe.exe"
```

macOS / Linux：

```bash
export FOOTBALL_FFMPEG=/path/to/ffmpeg
export FOOTBALL_FFPROBE=/path/to/ffprobe
```

可选的管线环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `FOOTBALL_PIPELINE_REPO` | `<项目>/src/pipeline` | 管线项目目录 |
| `FOOTBALL_PIPELINE_PYTHON` | `src/pipeline/.venv` 中的 Python | 管线解释器路径 |
| `FOOTBALL_PIPELINE_SCRIPT` | `<repo>/run_pipeline.py` | 管线入口脚本 |
| `FOOTBALL_FFMPEG` | `ffmpeg` | ffmpeg 可执行文件 |
| `FOOTBALL_FFPROBE` | `ffprobe` | ffprobe 可执行文件 |
| `FOOTBALL_PIPELINE_SAMPLE_FPS` | `30` | 管线采样帧率 |
| `FOOTBALL_PIPELINE_WORKERS` | 自动计算 | 并行 worker 数（1–8） |
| `FOOTBALL_LIVE_CLIP_SECONDS` | `30` | 比赛切片长度（秒） |

---

## 5. 启动应用

在仓库根目录执行：

```bash
uv run python src/main.py
```

默认等价于 `--no-infer 0`，启用完整功能。

### 无推理模式

如果新设备没有安装推理环境、FFmpeg 或模型权重：

```bash
uv run python src/main.py --no-infer 1
```

该模式会完全屏蔽比赛处理、Match Queue 和设备监控功能，但保留手工标注、视频回放、已有标注 JSON 加载、CSV/JSON 导入导出等能力。通过工具栏的 **Project Folder...** 选择固定结构的比赛项目文件夹即可。

---

## 6. 比赛项目文件夹结构

应用支持两种项目结构。

### 扁平目录

直接打开包含视频/数据库/标注文件的目录。

### 结构化比赛文件夹（推荐）

```text
match-project/
├── input/
│   ├── videos/
│   │   ├── first-half.mp4
│   │   └── second-half.mp4
│   ├── events/
│   │   └── project.sqlite          # 打开/新建项目时自动创建
│   └── config.json                 # 可选：球队名称、阵型等配置
└── output/
    ├── annotation/
    │   ├── first_half/
    │   │   ├── raw_coordinates.json
    │   │   └── metadata.json
    │   └── second_half/
    └── processing/                 # 比赛自动处理中间产物与检查点
```

- 检测结果由管线生成到 `output/annotation/<half>/`，包含 `raw_coordinates.json` 与 `metadata.json`
- 已有标注数据的项目可以直接打开，无需运行比赛处理
- 运行 **Process Match** 前需要有效的项目配置和视频文件

---

## 7. 可选验证

安装完成后可运行测试确认依赖完整：

```bash
uv run pytest -q
```

静态检查：

```bash
uv run ruff check .
uv run ruff format --check .
```

---

## 8. 常见问题

### `uv: command not found`

先安装 `uv`，然后重新打开终端：

- https://docs.astral.sh/uv/getting-started/installation/

### 启动时提示 `PySide6` 或依赖缺失

确认在仓库根目录执行了：

```bash
uv sync
```

并使用：

```bash
uv run python src/main.py
```

### 比赛处理提示找不到脚本或 Python

确认已执行：

```bash
uv sync --project src/pipeline
```

并确认以下文件存在：

```text
src/pipeline/run_pipeline.py
src/pipeline/.venv/Scripts/python.exe    # Windows
src/pipeline/.venv/bin/python            # macOS / Linux
```

也可以通过 `FOOTBALL_PIPELINE_REPO`、`FOOTBALL_PIPELINE_PYTHON`、`FOOTBALL_PIPELINE_SCRIPT` 手动覆盖。

### 比赛处理失败，提示模型文件缺失或无法加载

确认 `src/pipeline/weights/` 下已放入四个权重文件：

```text
detector_medium.pt
detector_medium.onnx
keypoints_main.pth
osnet_x0_25_msmt17.pt
```

### 比赛处理提示找不到 ffmpeg / ffprobe

安装 FFmpeg 并确保可执行文件在 `PATH` 中，或设置：

```text
FOOTBALL_FFMPEG
FOOTBALL_FFPROBE
```

### 新设备无法运行完整处理，但需要马上标注

使用无推理模式：

```bash
uv run python src/main.py --no-infer 1
```

然后通过 **Project Folder...** 打开已有的比赛项目文件夹。

---

## 9. 代码结构简介

```text
src/
├── main.py                  # 应用入口（--no-infer 0|1）
├── app/                     # PySide6 桌面应用
│   ├── annotation/          # 事件模型、模板、校验、服务
│   ├── core/                # 路径、日志、快捷键
│   ├── database/            # SQLite 连接、迁移、仓储
│   ├── detection/           # 检测加载、球场稳定、坐标转换
│   ├── export/              # CSV / JSON / shot.json 导出
│   ├── history/             # 撤销重做
│   ├── processing/          # 实时处理、Match Queue、设备监控
│   ├── ui/                  # 编辑器、表格、时间轴、对话框
│   └── video/               # 解码、缓存、回放控制
└── pipeline/                # 按功能拆分的推理管线
    ├── geometry/            # 球场布局与单应矩阵
    ├── detection/           # 目标检测、关键点模型与跟踪
    ├── postprocessing/      # 球轨迹、球队聚类、插值、平滑
    ├── coordinate_model.py  # 坐标提取编排
    ├── video_io.py          # 视频读写
    ├── annotated_video.py   # 标注视频渲染
    ├── video_runner.py      # 单视频处理
    ├── cli.py               # 命令行
    ├── run_pipeline.py      # 管线入口
    └── weights/             # 模型权重（Git 忽略）
```

---

## 10. 安全与数据说明

- 模型权重文件较大，未提交到 Git；请通过内部备份分发
- 运行日志写入 `data/logs/app.log`
- 本地生成的 SQLite 数据库、缓存、`.venv` 和日志均已在 `.gitignore` 中排除
- 检测 JSON 和标注数据默认保存在比赛项目文件夹内，不会上传到远程仓库
