# VCtools v2 使用说明

输入一段文字和一张首帧 PNG，程序让视觉语言模型（VLM）编写 Blender 场景，检查脚本、预览动作并按需修改。脚本提交后，使用 Cycles 在 CPU 或 A800 上独立渲染 5 秒的 H.264 视频。视频直接来自 3D 场景，流程不调用后续视频生成模型。

本项目基于 [Video-Coder](https://github.com/CYWang735/Video-Coder) 的推理流程，使用 mini-swe-agent、LiteLLM 和 Blender 的 Python 模块。这里提供推理代码、工具函数、提示词、环境锁文件和合成测试。训练流程、模型权重、凭证、数据集和历史实验产物均未打包。

## 1. 安装和自检

在仓库根目录用 Bash 执行。安装和自检都不需要 API Key。

- 使用 Linux x86_64、glibc 2.28 或更新版本、Bash、GNU sed 和 coreutils。程序会执行模型生成的 Bash 和 Python，请用普通账号运行，避免挂载敏感数据。
- 确保 `conda` 在 PATH 中，能访问 conda-forge 和 PyPI。安装系统 FFmpeg、FFprobe 和必要的图形运行库。CPU 模式无需桌面版 Blender 或 GPU。
- 默认使用 8 个 CPU 线程。安装后的环境约 1.6 GiB，下载、解包、缓存和输出还需额外磁盘空间。建议放在不含空格、冒号和符号链接的路径中，移动项目后在新位置重新安装。

以 Debian / Ubuntu 为例，缺少系统依赖时可由管理员安装。

```bash
sudo apt-get update
sudo apt-get install -y bash coreutils sed ffmpeg libgl1 libegl1 libx11-6 libxext6 libxrender1 libxi6 libxfixes3 libxkbcommon0 libsm6 libice6 libgomp1
```

```bash
bash envs/install.sh
bash envs/check.sh quick
bash run_our_bmk.sh --help
```

看到 `CHECKS PASSED` 后即可准备输入。`quick` 使用合成数据检查 Python 单测、短视频编解码、Cycles、OIDN 降噪和 26 个场景函数。可选的 `bash envs/check.sh full` 还会做 80 帧渲染、模拟模型交互、提交验收和异常场景检查，CPU 上可能需要数分钟。自检产物位于 `envs/checks/`。

| 文件 | 用途 |
|---|---|
| `envs/vcColor.linux-64.lock.txt` | 主 Conda 环境，包含 Python 3.11 和 pip 等基础组件。 |
| `envs/blender-libs.linux-64.lock.txt` | Blender 所需的附加动态库，单独安装到 `envs/blender-libs/`。 |
| `envs/requirements.lock.txt` | Python 依赖版本，包括 bpy 4.5.14、mini-swe-agent 2.4.6、LiteLLM 1.103.1。 |
| `envs/install_bpy.py` | 处理特定 CPython 3.11 版 bpy wheel 的已知元数据错误。仅在文件摘要和原始标签均符合预期时修复标签。 |
| `envs/bpy-python` | 渲染进程入口，清空继承的环境，使用独立的库、配置、缓存和临时目录。 |

安装脚本使用两个项目内的 Conda 前缀，无需手动激活。请用安装脚本完成整个过程，单独运行 pip 会遗漏动态库和运行目录。仓库只存放可重建环境所需的文本和脚本，二进制依赖在安装时下载。

### 可选的 CPU 首帧分析环境

在运行任务前，可在项目根目录用 Bash 单独安装视觉依赖。主解释器和 Blender 仍使用原环境。下面使用 SAM 2.1 Hiera Small、MoGe-2 ViT-S Normal 和 OpenCV。先核对 [SAM 2 许可](https://github.com/facebookresearch/sam2) 和 [MoGe-2 权重许可](https://huggingface.co/microsoft/moge-2-vits-normal)（CC BY-NC-SA 4.0，注意非商业使用条件）。权重、缓存和新环境均不提交到 Git。

```bash
set -euo pipefail
root="$PWD"
x="$root/envs/vcVision_cpu"
z="$root/envs/runtime/vision"
test ! -e "$x"
mkdir -p "$z"/{home,tmp,cache,pkgs,pip,src,weights}
export CONDA_PKGS_DIRS="$z/pkgs" PIP_CACHE_DIR="$z/pip" TMPDIR="$z/tmp"
conda create -y --copy --no-default-packages -p "$x" --file envs/vcColor.linux-64.lock.txt
export SAM2_BUILD_CUDA=0
"$x/bin/python" -IB -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.7.1+cpu torchvision==0.22.1+cpu
"$x/bin/python" -IB -m pip install --no-build-isolation -r envs/vision.requirements.lock.txt
fetch_source() {
    local name="$1" repo="$2" commit="$3" digest="$4"
    curl -fLsS --retry 2 "https://codeload.github.com/$repo/tar.gz/$commit" -o "$z/$name.tar.gz"
    echo "$digest  $z/$name.tar.gz" | sha256sum -c -
    mkdir "$z/src/$name"
    tar -xzf "$z/$name.tar.gz" --strip-components=1 -C "$z/src/$name"
}
fetch_source sam2 facebookresearch/sam2 2b90b9f5ceec907a1c18123530e92e794ad901a4 1f2fbfad3ffa38110368abac76c6ef9df9c282a66d5c2807bc94abf4d2fb30f8
fetch_source MoGe microsoft/MoGe 7ff472ddecc2f05fa2efc5396337b3e0de5f7247 d3679194a3ed08e42d0b56dc4e5d4663c2c13dca403255454dd127003aa66d2d
fetch_source utils3d-moge EasternJournalist/utils3d-moge 62f09d58509485564e24d5d9f6aac9ee9ebc0c37 a6917f2e641b1221daf2e2df06f4605e1754defa07abf4059fc514ddbebffc68
"$x/bin/python" -IB -m pip install --no-build-isolation --no-deps "$z/src/sam2" "$z/src/utils3d-moge"
"$x/bin/python" -IB -m pip check
curl -fLsS --retry 2 https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt -o "$z/weights/sam2.pt"
curl -fLsS --retry 2 https://huggingface.co/microsoft/moge-2-vits-normal/resolve/3e105a1bb4e1b8e432f7533703854b9397fd8905/model.pt -o "$z/weights/moge.pt"
```

视觉子进程仅加载本地权重，首次推理前校验其 SHA-256。SAM 2 不编译 CUDA 后处理扩展。MoGe 使用固定源码中的 v2 模块。模型输入只有首帧。缓存位于 `envs/runtime/vision/layouts/`，按首帧和处理程序摘要区分，包含原图衍生的编号图，请按输入数据同等保护。缺少视觉环境或子进程失败时记录 `unavailable` 并退回原图和文字，若仅缺深度可得到 `2d_only`。要比较完整布局效果请检查 `reference/manifest.json` 的 `status=ready`、区域数量和有效三维位置。记录被更改将导致校验失败。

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

### A800 渲染与 CUDA 缓存

使用 GPU 入口时，给容器分配一张可见的 A800，确保驱动支持 CUDA，且容器内可运行 `nvidia-smi`。GPU 预检限时 600 秒，CPU 预检限时 120 秒。缺少可用的单张 A800 时程序会提示 `GPU_FALLBACK` 并尝试 CPU。预检时若已经进入渲染后超时，程序会终止并打印阶段日志。

下面以硅基流动 Qwen、关闭思考、只跑 01 为例。根据安装位置调整输入和缓存目录。请在可信的、仅本人可读写的持久卷上创建缓存目录。把同一目录挂载给每次任务，可以跨容器复用缓存。

```bash
export VC_OPENVID_ROOT="$PWD/openvid_samples"
export VC_CUDA_STORE="$HOME/.cache/vctools-cuda"
mkdir -p -m 700 "$VC_CUDA_STORE"
bash run_gpu_qwen.sh demo_gpu_01 01
```

- 首次使用时会编译内核，预检通过后再在终端隐藏输入密钥。如果服务需要代理，可用 `VC_SF_PROXY` 指定不含凭据的代理地址。运行 ID 后可传多个编号，省略编号会依次执行 01–08。
- `VC_CUDA_STORE` 需要绝对路径，目录权限为 700，路径不要经过符号链接。不设置时默认保存到项目的 `envs/runtime/cuda-cache/`。如果每次启动都复制项目到临时目录，务必显式指向持久卷。只使用本人可信的缓存。
- 预检前按 Blender 版本、GPU 计算能力、驱动版本和 PTX 文件摘要匹配快照并校验文件，恢复到本次运行独立的 CUDA 缓存。检查 `our_bmk/<run-id>/preflight.json` 的 `report.cuda_cache`。`source=cold` 表示没有匹配快照，`restored` 表示已恢复文件，实际是否复用还要看首次渲染耗时。`local` 表示本次运行目录已有缓存。缓存不可用时查看 `CUDA_CACHE` 日志。缓存与视频、轨迹及模型服务的提示词缓存相互独立。
- 个人缓存和已安装环境不随 Git 仓库发布。使用其他机器或新驱动后，首次渲染可能重新编译。

## 4. 从输入到输出

顶层的 `run_our_bmk.sh` 准备项目私有运行环境，`run_our_bmk.py` 负责串行调度和最终发布。下表使用相对 `Video-Coder-RL/uni-agent/examples/video_coder/` 的路径，Python 模块均在 `video_coder_harness/` 内。

| 阶段 | 执行者与代码 | 数据如何流转 |
|---|---|---|
| 输入与配置 | `tasks.py`、`generate.py` | 校验文本、图片与摘要，将 `configs/gpt_local.yaml` 覆盖到 `configs/teacher.yaml`。 |
| 首帧分析 | `reference_vision.py`、`reference_layout.py` | 以图像为唯一输入生成编号图和只读布局。分割、相机、可见尺寸及 Blender 建议坐标可能漏检或出错，不能代表完整事件。 |
| 提示词增强 | 同一个 VLM，`prompt_enhance.py`、`models.py` | 有布局时，原文、原图、布局和编号图一起发给增强模型。沿用 `configs/prompt_enhance.md` 的七节结构和 400–800 英文词的提示，不强制标题、语言、围栏或词数。只使用已完成响应中的可见正文，不开放工具，不增加编程轮次。 |
| 编程交互 | VLM、`agent.py`、`turn_budget.py` | 首条输入保留选定描述、布局和原图。模型从空目录写 main.py，不能导入布局文件。提示词要求每轮调用一次 `bash`。若同轮收到多个动作，按顺序分别检查并执行，逐个记录结果。反馈包含剩余轮次和能否提交。 |
| 工具与预览 | `execution_policy.py`、`static_check.py`、`blender_exec.py` | `check_script main.py` 做静态检查，`run_blender main.py` 在独立进程中构建场景并返回预览图或错误。预览后若修改脚本，需要重新预览。 |
| 独立终渲与发布 | `run_bpy.py`、`renderer.py`、`video.py` 和顶层入口 | 核对输入、轨迹、脚本及函数库摘要。重新建场渲染，验证编码、帧数、时序和画面检查结果。仅验收通过后发布成片。 |

`context_policy.py` 只在编程请求副本中保留最近五轮 bash 及结果、当前文件全文和最近一次有图的预览。框架比较脚本摘要，显示匹配或过期。更早的渲染图不重复发送，原始轨迹仍然保留。按 `traj.json` 的 `call_id` 对照 `extensions.previews` 可查预览目录。

命令先经过上游的 `harness_violation()` 越界检查，通过后在独立 Bash 进程中运行。支持 GNU sed、管道、重定向、heredoc 和连续命令。每轮在 `workspace/.shell/` 中处理工作文件，环境变量与当前目录变化不会带入下一轮。框架同步普通 UTF-8 文件 `main.py`（最多 200000 字节），保留 `nl -ba main.py START END` 和编辑后的行数变化提示。Shell 不继承模型密钥，命令和 Python 静态检查不能保证文件或网络隔离。子进程拥有运行账号的权限。

`check_script` 和 `run_blender` 通过受控入口读取工作目录中的单个 Python 文件快照。每条 bash 调用建议只做一次预览，多次预览时只回传最后一组预览图片。只有通过预览且摘要匹配的 `main.py` 才可用单独一轮 `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 提交。预检会验证 Bash 和 sed 的基本操作。

编辑已有 `main.py` 时，反馈会附上本次命令前后的行数变化和简短差异，即使随后的检查失败也保留。行号变化后可用 `nl -ba main.py START END` 核对。常见的 `sed -i` 命令没有改变文件时会收到提醒。

当修改有明确目标且仍有时间验证时，优先继续修复。若修复停滞或预算紧张，可在同一任务中通过 bash 单独发送 `restore_last_good`。该命令用最近成功预览的源码覆盖当前 `main.py`，其间的改动会丢失。随后需重新 `run_blender main.py`，成功后另用一轮提交。整个流程至少预留三轮，耗尽轮次不会自动回退。

场景脚本通过 `import vc_tools as vc` 调用项目内的 26 个函数，涵盖材质、网格、插值、动画和相机投影。函数定义在 [vc_tools](Video-Coder-RL/uni-agent/examples/video_coder/video_coder_harness/vc_tools/__init__.py)，模型看到的接口说明见 [vc_tools.md](Video-Coder-RL/uni-agent/examples/video_coder/configs/vc_tools.md)。这些函数在 Blender 进程内执行。轨迹会保留写入代码的命令和执行反馈，不会把每次 Python 函数调用单列成 API 工具调用。`final_script.py` 依赖本项目的函数库和渲染入口。

| 默认设置 | 参数 |
|---|---|
| 编程预算 | 40 轮，交互限时 10,800 秒。剩余 10 轮时优先收尾，剩余 4 轮时优先提交可用版本。 |
| 预览 | 8 张 416×240 图像，4 samples，限时 1,200 秒。 |
| 终渲 | 832×480，16 FPS，80 帧，16 samples，限时 7,200 秒。 |
| 渲染器 | 默认 Cycles CPU 8 线程，A800 模式 Cycles CUDA 配 6 个 CPU 线程，OIDN CPU 降噪，最大 4 次反弹。 |

## 5. 输出与排查

每例的根目录为 `our_bmk/<run-id>/<编号>/`。任务详情在其下的 `run/tasks/openvid_<编号>/`。

| 位置 | 用途 |
|---|---|
| 样例目录的 `timing.json` | 单例开始到发布或失败的总用时、轨迹和各次渲染设备，排除批次预检。 |
| 样例目录的 `run.log`、`run/summary.json` | 执行日志、请求次数和验收状态。失败时先查看这两份文件。 |
| 任务目录的 `reference/` | 布局正文 first_frame_layout.py、编号图 first_frame_annotated.png 和 manifest.json。布局只包含数据，坐标以未旋转的 Blender 相机为原点，前向为 −Z。 |
| 任务目录的 `enhancement.json` | 编程前保存的原文、可见候选文本和实际采用的描述。候选缺失时为 null，截断时可保留可见片段。仅保留提取来源、响应类型和状态等必要信息，不保存原始响应或推理过程。 |
| 任务目录的 `result.json` | 退出原因、整例时间和增强阶段单独统计的用量。 |
| 任务目录的 `traj.json` | 编程回复、工具调用、反馈和预览信息。增强请求不作为编程轮次保存，实际采用的描述在首条用户消息中。 |
| 任务目录的 `run01/<轮次>/` | 每轮生成命令时的实际上下文、可见回复、工具调用和输入图片。默认开启。 |
| 任务目录的 `workspace/last_good_scene.py` | 本任务最近一次成功预览的 `main.py`。只保留一份，失败的预览不会覆盖它。 |
| 任务目录的 `workspace/previews/` | 各次预览的图片和报告。 |
| 任务目录的 `final_script.py`、`final_run/report.json` | 脚本快照和独立终渲报告。存在脚本快照不代表已发布成片。 |

### 逐轮编程日志

每个任务当前执行一次 rollout，目录名为 `run01`。例如样例 01 的第 2 轮位于
`our_bmk/<run-id>/01/run/tasks/openvid_01/run01/02/`。增强请求和预检不占用轮号。

```text
run01/
  01/
    input/request.json
    input/images.json
    output/response.json
    image/01.png
  02/
    input/request.json
    input/images.json
    output/response.json
    image/01.png
    image/02.jpg
```

- `input/request.json` 记录模型适配器完成上下文选择与格式转换后的请求。Qwen 读取 `messages`，Responses 读取 `input`，两者都带 `tools`。保留实际使用的任务描述、当前脚本和本轮可见的历史、工具反馈。请求头、密钥和加密内容不写入。
- `input/images.json` 按出现顺序将 `<image_01>` 等占位符映射到相对本轮目录的 `path` 和 `mime`。同一张图片多次出现会分别编号。根据记录的 MIME 类型和文件原始字节可还原 data URL。无图时映射为 `{}`。
- `output/response.json` 中的 `text` 是模型公开给出的说明，`commands` 是按顺序解析出的 bash 命令。模型只调用工具时 `text` 为空。需要原始顺序和参数时读取 `output` 中的消息及函数调用。日志不生成额外说明。
- 网络重试复用本轮输入，`attempts` 表示请求次数。失败轮次记录 `status=error` 和异常类型，格式错误会保留可解析的可见回复。构建 SFT 样本时可先筛选 `status=ok` 且有命令的轮次，再结合工具执行反馈与任务验收结果判断质量。缺少 `response.json` 表示该轮记录尚未完成。

### 其他排查信息

增强状态见 `result.json` 的 `enhancement`。成功时采用可见正文，关闭时直接使用原文。响应未完成（`IncompleteResponse`）、缺少状态（`MissingStatus`）、无正文（`EmptyText`）、无法提取（`UnsupportedOutput`）、拒答（`Refusal`）、意外工具调用（`UnexpectedToolCall`）或无法分离推理块（`UnseparatedReasoning`）时回退原文，具体原因见 `failure_reason`。场景边界标签会转义。网络重试、鉴权和预算规则不变。

新运行请用新的 `--run-id`。终渲和发布都会核对 `enhancement.json` 的版本、SHA256、选用的正文及轨迹中的首条输入。记录损坏或缺失会阻止发布。旧运行可继续查看原有 `result.json` 和 `traj.json`，无需回填。

- **依赖下载失败**　确认系统架构、网络和软件源提供锁定版本。遇到未知的 bpy 标签或摘要差异时，先核对包来源。
- **服务拒绝历史消息**　检查服务是否兼容 Responses 的推理项、工具调用及图像反馈。自动重试可能使请求次数多于编程轮数。
- **发布前检查**　运行记录可能含原始输入、图片、服务地址、模型回复和本机路径。请勿公开 `our_bmk/`、数据集、已安装环境或 `envs/runtime/`。仓库提供了 [.gitignore](.gitignore)，提交前仍应审查暂存文件。不要直接打包运行过的工作目录。
