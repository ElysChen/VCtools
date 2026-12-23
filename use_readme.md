# VCtools v2 使用说明

输入一段文字和一张首帧 PNG，程序让视觉语言模型（VLM）编写 Blender 场景，检查脚本、预览动作并按需修改。脚本提交后，CPU 使用 Cycles 独立渲染 5 秒的 H.264 视频。视频直接来自 3D 场景，流程不调用后续视频生成模型。

本项目基于 [Video-Coder](https://github.com/CYWang735/Video-Coder) 的推理流程，使用 mini-swe-agent、LiteLLM 和 Blender 的 Python 模块。这里提供推理代码、工具函数、提示词、环境锁文件和合成测试。训练流程、模型权重、凭证、数据集和历史实验产物均未打包。

## 1. 安装和自检

在仓库根目录用 Bash 执行。安装和自检都不需要 API Key。

- 使用 Linux x86_64、glibc 2.28 或更新版本。内核及当前容器必须允许 Landlock 和 seccomp。建议使用支持这些功能的独立非特权环境。程序会执行模型生成的 Python，内置检查有局限，运行账户不宜挂载敏感目录。
- 确保 `conda` 在 PATH 中，能访问 conda-forge 和 PyPI。安装系统 FFmpeg、FFprobe、libseccomp 和必要的图形运行库。无需桌面版 Blender 或 GPU。
- 默认使用 8 个 CPU 线程。安装后的环境约 1.6 GiB，下载、解包、缓存和输出还需额外磁盘空间。建议放在不含空格、冒号和符号链接的路径中，移动项目后在新位置重新安装。

以 Debian / Ubuntu 为例，缺少系统依赖时可由管理员安装。

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libseccomp2 libgl1 libegl1 libx11-6 libxext6 libxrender1 libxi6 libxfixes3 libxkbcommon0 libsm6 libice6 libgomp1
```

```bash
bash envs/install.sh
bash envs/check.sh quick
bash run_our_bmk.sh --help
```

看到 `CHECKS PASSED` 后即可准备输入。`quick` 使用合成数据检查 Python 单测、短视频编解码、Cycles、OIDN 降噪、进程隔离和 26 个场景函数。可选的 `bash envs/check.sh full` 还会做 80 帧渲染、模拟模型交互、提交验收和异常场景检查，CPU 上可能需要数分钟。自检产物位于 `envs/checks/`。

| 文件 | 用途 |
|---|---|
| `envs/vcColor.linux-64.lock.txt` | 主 Conda 环境，包含 Python 3.11 和 pip 等基础组件。 |
| `envs/blender-libs.linux-64.lock.txt` | Blender 所需的附加动态库，单独安装到 `envs/blender-libs/`。 |
| `envs/requirements.lock.txt` | Python 依赖版本，包括 bpy 4.5.14、mini-swe-agent 2.4.6、LiteLLM 1.103.1。 |
| `envs/install_bpy.py` | 处理特定 CPython 3.11 版 bpy wheel 的已知元数据错误。仅在文件摘要和原始标签均符合预期时修复标签。 |
| `envs/bpy-python` | 渲染进程入口，清空继承的环境，使用独立的库、配置、缓存和临时目录。 |

安装脚本使用两个项目内的 Conda 前缀，无需手动激活。请用安装脚本完成整个过程，单独运行 pip 会遗漏动态库和运行目录。仓库只存放可重建环境所需的文本和脚本，二进制依赖在安装时下载。

## 2. 准备输入

默认读取仓库根目录下的 `openvid_samples/`。只需提供本次要运行的编号，可使用 `01` 至 `08`。

```text
openvid_samples/
├── 01/
│   ├── prompt.txt
│   └── first_frame.png
└── 02/
    ├── prompt.txt
    └── first_frame.png
```

每个目录下只需非空的 UTF-8 文字和单帧 PNG。请用普通文件，避免符号链接和硬链接。基准入口仅读取这两份输入，无需真实视频或解码元数据。也可设置 `export VC_OPENVID_ROOT=/absolute/path/to/samples`。相对路径始终按仓库根目录解析。

如果还没有数据，可在首次安装后运行下面的代码创建一份最小示例。已有 `01` 目录时会退出，避免覆盖文件。

```bash
envs/vcColor/bin/python -I -B - <<'PY'
from pathlib import Path
from PIL import Image, ImageDraw
d = Path("openvid_samples/01")
d.mkdir(parents=True, exist_ok=False)
im = Image.new("RGB", (832, 480), "#e9e5d9")
draw = ImageDraw.Draw(im)
draw.rectangle((0, 320, 831, 479), fill="#b2bcc0")
draw.ellipse((104, 315, 250, 341), fill="#899398")
draw.ellipse((96, 192, 232, 328), fill="#d74334")
im.save(d / "first_frame.png")
(d / "prompt.txt").write_text(
    "A red ball rolls smoothly to the right across a light gray floor. The camera stays fixed.",
    encoding="utf-8",
)
PY
```

## 3. 配置模型并运行

使用自己有权限访问的 HTTPS 服务。模型需要支持 OpenAI Responses API、图片输入、函数调用及在工具结果中接收预览图。服务地址填 API 根地址（通常以 `/v1` 结尾），不含 `/responses`、密钥、查询参数或片段。模型名采用 LiteLLM 的 `openai/<模型 ID>` 格式。默认推理强度为 `high`，请核对服务支持情况。

以下为交互式 Bash 命令。输入的密钥不会回显，也不必把它写入脚本或 shell 历史。`.env.example` 仅列出变量名，启动脚本不会自动加载它。正式推理会向所选服务发送文字、首帧、交互历史和预览图，可能产生费用。

```bash
(
  set -eu
  read -rp 'HTTPS API base URL: ' GPT_API_BASE
  read -rp 'Model (openai/<model-id>): ' VC_MODEL
  read -rsp 'API key: ' GPT_API_KEY
  printf '\n'
  export GPT_API_BASE VC_MODEL GPT_API_KEY
  bash run_our_bmk.sh --run-id demo_01 01
)
```

子 shell 退出后，其中新输入的变量随之清除。如果要串行跑多个样例，在上面同一个子 shell 内将最后一条命令换成 `bash run_our_bmk.sh --run-id demo_batch 02 03`，并事先准备相应输入。

- 每次使用新的 `--run-id`。名称为 1–64 个字符，首字符是英文字母或数字，其余允许英文字母、数字、下划线和连字符。
- 每个编号在同一批次只能出现一次。启动后先做一次 4 帧合成预检，再依次打印 `START` 和 `ACCEPTED` 或 `FAILED`。认证失败等错误可能提前结束批次。
- 成功示例的视频位于 `our_bmk/demo_01/01/output.mp4`。已有批次目录不会被复用。

### 使用 Qwen（可选）

`--qwen` 连接已启动的视觉版 vLLM，不启动模型或建立隧道。服务需支持 Responses API、图片和工具调用。默认使用 `Qwen3.8-27B`、`medium` 推理强度和本机转发地址 `http://127.0.0.1:18227/v1`。同机直连时将端口换为 `18027`。仅此模式允许回环地址使用 HTTP，远程地址仍须 HTTPS。

以下示例使用同级的部署目录和样本目录；也可自行提供 `QWEN_API_KEY`，不会回退到 GPT 密钥。

```bash
(
  set -eu
  QWEN_API_KEY="$(cat ../qwen_serve/.key)"
  export QWEN_API_KEY QWEN_MODEL=Qwen3.8-27B
  export QWEN_API_BASE=http://127.0.0.1:18227/v1
  export VC_OPENVID_ROOT="$(realpath -e ../openvid_samples)"
  bash run_our_bmk.sh --qwen --run-id "qwen_$(date +%Y%m%d_%H%M%S)" 01
)
```

仅测首帧时，在上面的环境变量生效后用 `bash test_reconstruction.sh --qwen 01` 代替完整运行命令。样本必填（01–08，可多选），自动生成运行 ID。省略 `--qwen` 使用 GPT 配置；默认 CPU，`--gpu` 使用 CUDA。只执行重建，不跑提示词增强、视频预检、动画或最终视频渲染。

可在 `--qwen` 后按需指定各阶段强度（`low`、`medium`、`xhigh`，未指定沿用 `medium`）。`low` 不是关闭思考。沿用上面的环境变量：

```bash
bash run_our_bmk.sh --qwen --run-id "staged_$(date +%Y%m%d_%H%M%S)" \
  --enhance-effort medium --plan-effort xhigh --code-effort medium \
  --repair-effort low --preview-effort medium --finish-effort low 01
```

`enhance` 是首帧和提示词增强，`plan` 是 Agent 首轮。后续按上一轮结果选择：工具或格式错误用 `repair`，进入预留轮次用 `finish`，成功预览后用 `preview`，其他轮次用 `code`。阶段按此顺序优先匹配，不预判下一条命令。提交后渲染不调用模型。批次目录的 `stage_efforts.json` 记录本次覆盖项。

## 4. 从输入到输出

顶层的 `run_our_bmk.sh` 准备项目私有运行环境，`run_our_bmk.py` 负责串行调度和最终发布。下表使用相对 `Video-Coder-RL/uni-agent/examples/video_coder/` 的路径，Python 模块均在 `video_coder_harness/` 内。

| 阶段 | 执行者与代码 | 数据如何流转 |
|---|---|---|
| 输入与配置 | `tasks.py`、`generate.py` | 校验文本、图片与摘要，将 `configs/gpt_local.yaml` 覆盖到 `configs/teacher.yaml`。 |
| 提示词增强 | 同一个 VLM，`prompt_enhance.py`、`models.py` | 沿用 `configs/prompt_enhance.md` 的七节结构和 400–800 英文词的提示，不强制标题、语言、围栏或词数。只使用已完成响应中的可见正文，不开放工具，不增加编程轮次。 |
| 编程交互 | VLM、`agent.py`、`turn_budget.py` | 把选定的场景说明和原首帧送入编程阶段。模型每轮调用一次受限的 `bash`，写入、查看或修改 `main.py`。反馈包含剩余轮次和能否提交。 |
| 工具与预览 | `execution_policy.py`、`static_check.py`、`blender_exec.py` | `check_script main.py` 做静态检查，`run_blender main.py` 在受限进程中构建场景并返回预览图或错误。预览后若修改脚本，需要重新预览。 |
| 独立终渲与发布 | `run_bpy.py`、`renderer.py`、`video.py` 和顶层入口 | 核对输入、轨迹、脚本及函数库摘要。重新建场渲染，验证编码、帧数、时序和画面检查结果。仅验收通过后发布成片。 |

场景脚本通过 `import vc_tools as vc` 调用项目内的 26 个函数，涵盖材质、网格、插值、动画和相机投影。函数定义在 [vc_tools](Video-Coder-RL/uni-agent/examples/video_coder/video_coder_harness/vc_tools/__init__.py)，模型看到的接口说明见 [vc_tools.md](Video-Coder-RL/uni-agent/examples/video_coder/configs/vc_tools.md)。这些函数在 Blender 进程内执行。轨迹会保留写入代码的命令和执行反馈，不会把每次 Python 函数调用单列成 API 工具调用。`final_script.py` 依赖本项目的函数库和渲染入口。

| 默认设置 | 参数 |
|---|---|
| 首帧重建预算 | 40 轮，剩余 6 轮收尾，剩余 2 轮优先提交。与提示词增强并行，不占动画轮次。 |
| 动画预算 | 100 轮，交互限时 10,800 秒。剩余 10 轮时优先收尾，剩余 4 轮时优先提交可用版本。 |
| 预览 | 8 张 416×240 图像，4 samples，限时 1,200 秒。 |
| 终渲 | 832×480，16 FPS，80 帧，16 samples，限时 7,200 秒。 |
| 渲染器 | Cycles CPU，8 线程，OIDN CPU 降噪，最大 4 次反弹。 |

## 5. 输出与排查

每例的根目录为 `our_bmk/<run-id>/<编号>/`。任务详情在其下的 `run/tasks/openvid_<编号>/`。

| 位置 | 用途 |
|---|---|
| 样例目录的 `run.log`、`run/summary.json` | 执行日志、请求次数和验收状态。失败时先查看这两份文件。 |
| 任务目录的 `enhancement.json` | 编程前保存的原文、可见候选文本和实际采用的描述。候选缺失时为 null，截断时可保留可见片段。仅保留提取来源、响应类型和状态等必要信息，不保存原始响应或推理过程。 |
| 任务目录的 `result.json` | 退出原因、整例时间和增强阶段单独统计的用量。 |
| 任务目录的 `reconstruction_traj.json`、`reconstruction.json` | 重建轨迹、轮次和 MSE 历史。`comparisons` 按预览顺序记录相对路径，与 `mse_history` 一一对应。每次有图的预览保存 `comparison.png`（左至右：缩放到预览尺寸的原图、重建图、绝对 RGB 差值图）和 `difference.png`。拼图只作日志，不额外发给模型。 |
| 任务目录的 `reconstructed_main.py` | `echo FIRST_FRAME_COMPLETE` 提交已预览版本后的快照。两分支完成后，动画直接编辑原 `workspace/main.py`；首帧未成功提交则不进入动画。 |
| 任务目录的 `traj.json` | 动画回复、工具调用、反馈和预览信息。增强请求不作为编程轮次保存，实际采用的描述在首条用户消息中。 |
| 任务目录的 `workspace/previews/` | 各次预览的图片和报告。 |
| 任务目录的 `final_script.py`、`final_run/report.json` | 脚本快照和独立终渲报告。存在脚本快照不代表已发布成片。 |

增强状态见 `result.json` 的 `enhancement`。成功时采用可见正文，关闭时直接使用原文。响应未完成（`IncompleteResponse`）、缺少状态（`MissingStatus`）、无正文（`EmptyText`）、无法提取（`UnsupportedOutput`）、拒答（`Refusal`）、意外工具调用（`UnexpectedToolCall`）或无法分离推理块（`UnseparatedReasoning`）时回退原文，具体原因见 `failure_reason`。场景边界标签会转义。网络重试、鉴权和预算规则不变。

新运行请用新的 `--run-id`。终渲和发布都会核对 `enhancement.json` 的版本、SHA256、选用的正文及轨迹中的首条输入。记录损坏或缺失会阻止发布。旧运行可继续查看原有 `result.json` 和 `traj.json`，无需回填。

- **依赖下载失败**　确认系统架构、网络和软件源提供锁定版本。遇到未知的 bpy 标签或摘要差异时，先核对包来源。
- **隔离检查失败**　确认 Linux 内核和容器允许 Landlock、seccomp，且系统已安装 `libseccomp.so.2`。保留隔离检查，使用支持这些功能的运行环境。
- **服务拒绝历史消息**　检查服务是否兼容 Responses 的推理项、工具调用及图像反馈。自动重试可能使请求次数多于编程轮数。
- **发布前检查**　运行记录可能含原始输入、图片、服务地址、模型回复和本机路径。请勿公开 `our_bmk/`、数据集、已安装环境或 `envs/runtime/`。仓库提供了 [.gitignore](.gitignore)，提交前仍应审查暂存文件。不要直接打包运行过的工作目录。
