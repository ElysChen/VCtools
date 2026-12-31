# VCtools v2 使用说明

输入一段文字和一张首帧 PNG，程序让视觉语言模型（VLM）编写 Blender 场景，检查脚本、预览动作并按需修改。脚本提交后，使用 Cycles 在 CPU 或 A800 上独立渲染 81 帧、16 FPS 的 H.264 视频。第 81 帧的时间戳为 5 秒，视频总时长为 5.0625 秒。视频直接来自 3D 场景，流程不调用后续视频生成模型。

本项目基于 [Video-Coder](https://github.com/CYWang735/Video-Coder) 的推理流程，使用 mini-swe-agent、LiteLLM 和 Blender 的 Python 模块。这里提供推理代码、工具函数、提示词、环境锁文件和合成测试。训练流程、模型权重、凭证、数据集和历史实验产物均未打包。

## 1. 安装和自检

在仓库根目录用 Bash 执行。安装和离线自检不需要 GPU 或 API Key。只需管理一个项目级 Conda 环境 `envs/CGUA`。脚本按路径选择解释器，无需手动激活环境、安装 uv 或构建镜像。

- 使用 Linux x86_64。建议使用 Ubuntu 22.04 或更新版本，已验证的部分推理 wheel 使用 manylinux_2_34。确保 Conda 在 PATH 中，项目绝对路径不含空格、冒号或符号链接。环境包含绝对路径，移动项目后应在新位置重新安装。
- 准备好软件包和权重的下载空间。安装需要访问 conda-forge、PyPI、PyTorch CPU wheel 源、GitHub、Meta 和 Hugging Face。安装前请核对 [SAM 2 许可](https://github.com/facebookresearch/sam2) 和 [MoGe-2 权重许可](https://huggingface.co/microsoft/moge-2-vits-normal)（CC BY-NC-SA 4.0，注意非商业使用条件）。
- 程序会执行模型生成的 Bash 和 Python。推荐普通账号，避免挂载敏感数据。若用共享文件系统，在开发机的最终路径安装，计算容器必须挂载相同绝对路径，并具备兼容的系统库、FFmpeg 和 FFprobe。GPU 模式还需要可见的 A800 及兼容驱动。

Debian / Ubuntu 缺少基础工具或图形运行库时，可由管理员安装。

```bash
sudo apt-get update
sudo apt-get install -y bash coreutils sed curl ca-certificates tar ffmpeg libgl1 libegl1 libx11-6 libxext6 libxrender1 libxi6 libxfixes3 libxkbcommon0 libsm6 libice6 libgomp1
```

在项目根目录安装并验证。

```bash
bash envs/install.sh
bash envs/check.sh quick
bash run_our_bmk.sh --help
```

`install.sh` 安装下表中的三个组件和首帧分析权重。安装后可选用 `conda activate "$PWD/envs/CGUA"`。开发机上可以不装 NVIDIA 驱动，本地 Qwen 请在 GPU 机器上启动。

| 目录 | 用途 | 依赖清单（均在 envs 下） |
|---|---|---|
| `envs/CGUA` | Conda 主环境，Python 3.11.18、Harness、bpy 4.5.14 和 Blender 动态库 | `CGUA.linux-64.lock.txt`、`requirements.lock.txt` |
| `envs/CGUA/components/vision` | 独立 venv，使用 CPU 版 PyTorch 2.7.1、SAM 2.1 Hiera Small 和 MoGe-2 ViT-S | `vision.requirements.lock.txt` 和安装脚本中锁定的源码 |
| `envs/CGUA/components/inference` | 独立 venv，使用 PyTorch 2.10.0+cu128、vLLM 0.19.1、Transformers 5.8.1 | `inference.requirements.lock.txt` |

两个 venv 共用主解释器，各自加载所需版本的 NumPy、PyTorch 和其他库。不要把三份 pip 清单装入同一个 site-packages。`envs/install_bpy.py` 处理特定 bpy wheel 的标签问题，`envs/bpy-python` 负责渲染进程的动态库路径及临时目录。模型、编译缓存、临时文件均在 `envs/runtime/`，与 CGUA 分开保存。安装脚本不会下载约 55.6 GB 的 Qwen 权重，使用远程模型时无需下载。

`quick` 检查三个组件、工具和轨迹单测、视频编解码、Cycles、OIDN 及场景函数。看到 `CHECKS PASSED` 表示通过。可选的 `bash envs/check.sh full` 还会做 81 帧合成渲染、模拟模型交互与提交验收。自检产物位于 `envs/checks/`。

首帧分析仅使用本地权重和输入首帧，首次推理前会核验权重 SHA-256。缓存位于 `envs/runtime/vision/layouts/`，包含原图衍生的编号图，请按输入数据同等保护。缺少视觉环境或子进程失败时记录 `unavailable` 并退回原图和文字，若仅缺深度可得到 `2d_only`。完整布局可核查 `reference/manifest.json` 中的 `status=ready`、区域数量和三维位置。

## 2. 准备输入

Astra 串行、并行 `--samples` 和本地 Qwen 均使用仓库根目录相对路径 `../../our_input_vc/`。通用入口 `run_our_bmk.sh` 默认使用 `openvid_samples/`。目录结构相同，只需提供本次运行的编号，可使用 `01` 至 `08`。

```text
openvid_samples/
├── 01/
│   ├── prompt.txt
│   └── first_frame.png
└── 02/
    ├── prompt.txt
    └── first_frame.png
```

每个目录下只需非空的 UTF-8 文字和单帧 PNG。请用普通文件，避免符号链接和硬链接。基准入口仅读取这两份输入，无需真实视频或解码元数据。通用入口也可设置 `export VC_OPENVID_ROOT=/absolute/path/to/samples`。相对路径始终按仓库根目录解析。

如果还没有数据，可在首次安装后运行下面的代码为通用入口创建最小示例。用于 Astra 专用脚本或本地 Qwen 时，把代码中的 `openvid_samples/01` 改为 `../../our_input_vc/01`。已有 `01` 目录时会退出，避免覆盖文件。

```bash
envs/CGUA/bin/python -I -B - <<'PY'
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

**通过 SS-MLP 提交单卡任务**，请按 [README 的 A800 提交流程](README.md#在-a800-上提交任务) 操作。使用 [Qwen 任务入口](scripts/job_qwen.sh) 时只需先下载下方权重，脚本自动管理 vLLM。使用 [Astra 任务入口](scripts/job_astra.sh) 时可选择授权的专用中继，任务启动后在容器终端隐藏输入密钥。下文的手动启动方式供直接使用 GPU 主机或已有容器时选择。

### Astra 通过 Responses API 运行

使用 Batch 网关和 A800 时，可直接参考下方的 Astra 专用入口。以下通用入口可自行指定服务地址和模型名。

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

### 在 A800 上使用 Astra 专用入口

专用入口使用 Batch 网关 `https://aihub-batch.prod.shu.team/v1`，仍通过 `/v1/responses` 逐轮请求 Astra。请使用有该网关和模型权限的密钥。在能直连网关的任务容器中执行下列命令。入口按编号从仓库根目录的 `../../our_input_vc/` 读取输入，会清空代理变量。先用 `--check` 离线核对环境路径、配置和输入。正式运行时在交互终端按提示输入密钥。若容器不能直连网关，需要先解决网络接入问题，安装 CGUA 不会建立中继。

```bash
bash run_gpu_astra.sh --check astra_demo_01 01
bash run_gpu_astra.sh astra_demo_01 01
```

### 在一个 A800 任务内并行采集 Astra 轨迹

一个任务、一个副本，按 GPU UUID 分配执行进程，空位从同一队列继续领取样例。每例独立调用一次生成入口，保留首帧分析、提示词增强、Astra high、40 轮、8 张预览以及 81 帧、16 FPS 验收。先按 [README 公共准备](README.md#公共准备) 设置 `ROOT`、`WORKDIR`、`IMAGE`。以下命令在开发机项目根目录的同一个 Bash 会话执行。

#### 选择一个输入来源

| 参数 | 输入及顺序 |
|---|---|
| `--samples 01 03 04` | 保留基准校验，从 `../../our_input_vc` 按给定顺序读取 01～08 中的编号 |
| `--dataset-root "$DATA"` | 按目录名的字典序扫描 `$DATA/<ID>/prompt.txt` 和 `$DATA/<ID>/first_frame.png` |
| `--manifest "$DATA/dataset.jsonl"` | 按 UTF-8 JSONL 文件的非空行顺序读取，示例如下 |

```jsonl
{"id":"000001","prompt":"一只红球从斜坡滚下。","first_frame":"images/000001.png"}
{"id":"scene_B","prompt":"一只小船经过木桥。","first_frame":"images/scene_B.png"}
```

JSONL 每行恰好含上面三个字段，图片路径相对清单所在目录或使用绝对路径，不能含 `..` 路径段。输入须在开发机和容器相同路径可读，使用直接文件，避免软链接、硬链接。首帧为单张 PNG，文字按原流程去首尾空白。ID 为 1～96 位字符串，首位为英文字母或数字，后续还可以用 `_-.`，保留前导零，不可重复或与批次控制文件、`monitoring` 同名。内部任务名为 `openvid_<ID>`。

两种数据集入口无需 `../../our_input_vc`。可追加 `--offset 100 --limit 50` 跳过前 100 条再取 50 条（默认从 0 开始，0 条上限表示不限），或用 `--ids 000001 scene_B` 按源顺序选取指定 ID。不要同时使用两种筛选。检查会读取所选文字和图片并计算摘要。批次开始后不要移动或改写输入、清单、代码和环境。

#### 预览与提交

下面用现有目录演示双卡。将 `DATA` 换成实际数据集路径。每张卡建议先配 12 CPU、32 GiB 主机内存、四路并发。单卡可设 `GPUS=1`，更大规模先查同一节点余量。任务内和平台申请的卡数必须一致。`our_bmk` 应属于开发机账号且权限为 700，输出根目录必须在项目 `sft_data/` 下，已有目录需同属主、权限 700 且无软链接。

```bash
DATA="$(realpath ../../our_input_vc)"
SOURCE=(--dataset-root "$DATA")
# 改用 JSONL 时替换 SOURCE，或改为 SOURCE=(--samples 01 02 03 04)
# SOURCE=(--manifest "$DATA/dataset.jsonl" --offset 0 --limit 100)
GPUS=2
RUN="astra_collection_$(date +%Y%m%d_%H%M%S)"
SESSION="$RUN"
DIR="$ROOT/sft_data/Astra/$RUN"
ROUTE=()
# 仅在允许使用开发机到 Batch 网关的专用中继时启用下一行
# ROUTE=(--allow-relay --relay-reserve-minutes 60)
ARGS=(-c a800 -q aq -j vc-astra-parallel -n 1 -p normal --gpu "$GPUS"
      --cpu "$((12 * GPUS))" --mem "$((32 * GPUS))" -i "$IMAGE"
      --max-retry 0 --no-resubmit --pfs --pfs-workdir "$WORKDIR")
OPTIONS=(--run-id "$RUN" "${SOURCE[@]}" --output-root sft_data/Astra
         --num-gpus "$GPUS" --workers-per-gpu 4 --startup-interval 20
         --monitor-interval 1 "${ROUTE[@]}")
CMD=(bash scripts/job_astra_parallel.sh "${OPTIONS[@]}" --session-id "$SESSION")
"${CMD[@]}" --check && ssmlp submit "${ARGS[@]}" --dry-run -- "${CMD[@]}"
```

`--check` 离线检查输入、环境和计划，不申请 GPU、不调用模型。`--dry-run` 在平台预览。确认配置、模板 RDMA、余量和任务命令后提交一次。normal 调度可能触发平台抢占。

```bash
ssmlp submit "${ARGS[@]}" --no-log -- "${CMD[@]}"
read -rp 'Astra job ID: ' JOB
ssmlp job info "$JOB" -c a800 --no-collect
ssmlp job logs "$JOB" --tail 30
```

仅出现 `NEED_RELAY` 时，在 10 分钟内启动仅通往 Batch 网关的加密中继。开发机需要保持在线。直连成功时跳过此步。

```bash
read -rp 'Developer private IPv4: ' DEV_IP
tmux new-session -d -s "$SESSION" -c "$ROOT" bash scripts/job_astra_parallel.sh --relay "$SESSION" "$DEV_IP"
ssmlp job logs "$JOB" --tail 30
```

**中继从开发机启动起最多 48 小时**。调度器按中继就绪文件的时间估算到期时间。默认提前 60 分钟停止派发，允许在跑样例继续，日志标记 `relay_draining`。按长样例耗时调整 `--relay-reserve-minutes`（1～2879）。预留时间不保证所有样例赶在到期前完成。直连不受此限制。

出现 `KEY_READY` 后在交互终端执行下列命令。核对本人任务，只在隐藏提示处输入有 Batch 和 Astra 权限的密钥。整批共用一次认证，切勿将密钥写入命令、脚本、日志或 PFS。参见 [Astra 密钥交接](README.md#提交-astra)。

```bash
ssmlp job exec -p worker-0 "$JOB" -- bash "$ROOT/scripts/job_astra_parallel.sh" --send-key "$SESSION"
ssmlp job logs "$JOB" --tail 30
```

默认每隔 20 秒启动一个初始进程，后续空位直接补入。每例只看到一张 GPU，CPU 按 6 个逻辑 CPU 一组共享。无 CUDA 设备时会警告并保留一个 CPU 执行位。实际卡数与申请部分不符时停止。每次尝试都独立预检，同一 GPU 架构、驱动、bpy 和内核可复用兼容的持久快照，预检按绑定的 UUID 查询。正常退出并交接后清理本次生成的独立工作缓存，异常中断或仍有进程时可能留存。不会扫描清理其他批次。

#### 查看结果、统计与恢复

```bash
cat "$DIR/batch_status.json"
tail -n 20 "$DIR/scheduler.log"
# 以下两条用于数据集模式，ID 改成实际样例
ID=01
cat "$DIR/$ID/status.json"
wc -l "$DIR/collection_index.jsonl"
tail -n 20 "$DIR/$ID/attempt-001/run.log"
# 退出时自动汇总，也可基于当前已有数据重新生成报告
envs/CGUA/bin/python -IB scripts/resource_summary.py "$DIR"
cat "$DIR/monitoring/resource_summary.md"
```

- 数据集模式固定 `dataset_manifest.jsonl` 及摘要。`batch_status.json` 通常每 30 秒更新总数和各状态计数，状态变化即时写入 `<ID>/status.json`。未派发的样例尚无目录。仅验收与权限交接均成功的样例进入 `collection_index.jsonl`，其中各路径均相对批次目录。基准模式保留原有整批状态结构。
- 在 `<ID>/attempt-001/` 查看 `input.json`（数据集）、`tasks.json`、`preflight.json`、`timing.json`、`run/tasks/openvid_<ID>/traj.json` 和验收通过的 `output.mp4`。基准单例计时排除预检。数据集单例计时包含生成入口内部的预检，`preflight_seconds` 只统计 Blender 报告的执行秒数。两种计时都排除 chown。
- `monitoring/` 保存整卡、容器、Worker 采样 CSV 及资源汇总 JSON 和 Markdown。整卡占用不能均摊到样例，短峰值可能漏采。RPM 按请求时间、TPM 按响应时间估算，含增强和可识别的重试。时间戳或用量缺失时统计不完整，不能代表整个共享网关项目。按自然分钟和滚动 60 秒分别查看峰值。参考额度可在离线汇总命令后追加 `--rpm-limit 1000 --tpm-limit 20000000` 调整，仅用于计算占比。吞吐按记录的批次耗时和卡数计算，不累加并发用时。
- 普通失败保留并继续，致命错误停止派发，失败产物也交接。强停可能跳过收尾。确认旧任务已结束，保持原 `RUN`、输入、筛选及资源配置，使用新会话重新预览。成功样例核验后跳过，交接未完成时先修复，中断样例新建 attempt 从头运行。只有显式增加 `--retry-failed` 才重跑普通失败样例。恢复时从逐例状态重建索引，输入或已验收文件变化会中止恢复。

```bash
SESSION="resume_$(date +%Y%m%d_%H%M%S)"
CMD=(bash scripts/job_astra_parallel.sh "${OPTIONS[@]}" --session-id "$SESSION" --resume)
# 如需重跑失败样例，追加 CMD+=(--retry-failed)
"${CMD[@]}" --check && ssmlp submit "${ARGS[@]}" --dry-run -- "${CMD[@]}"
# 重新核对预览后，沿用上面的正式提交与密钥交接步骤，使用新 JOB 和 SESSION
```

离线回归用 `envs/CGUA/bin/python -IB tests/test_astra_parallel.py -v` 和 `envs/CGUA/bin/python -IB tests/test_astra_collection.py -v`。模拟设备测试无法替代多卡实测。

### 在单张 A800 上运行本地 Qwen

仅这条路线需要本地模型权重。请先按模型许可获得官方 Qwen3.8-27B BF16 权重。下面的命令可在能访问 Hugging Face 的开发机执行。已有完整权重时跳过下载。

```bash
envs/CGUA/components/inference/bin/hf download Qwen/Qwen3.8-27B \
    --local-dir "$PWD/envs/runtime/models/Qwen3.8-27B"
```

在 GPU 主机或同一任务容器中，用第一个终端启动模型服务。示例使用一张 A800 80 GB，建议 6 CPU、64 GiB 主机内存，预留部分显存给 Cycles。集群上先把项目、环境、权重和输入目录挂载到与开发机相同的路径。

```bash
export PATH="$PWD/envs/CGUA/components/inference/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
envs/CGUA/components/inference/bin/python -Bu -m vllm.entrypoints.openai.api_server \
    --model "$PWD/envs/runtime/models/Qwen3.8-27B" --served-model-name Qwen/Qwen3.8-27B \
    --host 127.0.0.1 --port 8000 --dtype bfloat16 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.86 --max-model-len 73728 --max-num-seqs 1 \
    --max-num-batched-tokens 4096 --enforce-eager --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":9,"video":0}' --skip-mm-profiling \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --chat-template-content-format openai --enable-prompt-tokens-details
```

在同一主机或容器的第二个终端进入项目根目录。本地入口只向 `http://127.0.0.1:8000/v1/chat/completions` 发送模型请求，无需外部 API Key。保留提示词增强，关闭 thinking，工具预览图直接放在对应的 `role=tool` 消息里。如果最近一次预览已移出上下文中的五轮工具调用窗口，Harness 会将它作为工作区信息保留。

```bash
# 查看模型是否就绪。可选的 --check 只用两张合成图片验证工具调用。
curl -fsS --noproxy '*' http://127.0.0.1:8000/v1/models
envs/CGUA/bin/python -IBu run_qwen_local.py --check
```

下面两条命令按需选择一条，每次使用新的运行 ID。

```bash
# 单个样例
envs/CGUA/bin/python -IBu run_qwen_local.py --run-id local_demo_01 01

# 同一服务按给定顺序串行运行三个样例
envs/CGUA/bin/python -IBu run_qwen_local.py --run-id local_demo_01_03 01 02 03
```

- 在 `--run-id` 后明确列出至少一个不重复的编号（01–08）。输入为 `../../our_input_vc/<编号>/prompt.txt` 和 `first_frame.png`。所有输入通过检查后，整批执行一次 Blender 预检和一次图文工具自检。
- 每例独立增强、编程（最多 40 轮）、验收和计时。计时从该例开始到发布或失败，不含模型服务启动和整批预检。结果保存在 `our_bmk/<run-id>/<编号>/`。成功时可查看 `output.mp4`，每例的 `timing.json` 记录耗时及轨迹、视频是否已保存。
- 普通单例失败（例如耗尽轮数）后继续下一例。协议错误、意外返回思考内容、致命服务错误或未处理的异常会中止批次。只要有失败，命令就以非零状态退出。运行完毕后在第一个终端停止本次服务。

### A800 渲染与 CUDA 缓存

每个 GPU 渲染进程使用一张可见的 A800，确保驱动支持 CUDA，且容器内可运行 `nvidia-smi`。GPU 预检限时 600 秒，CPU 预检限时 120 秒。缺少可用的单张 A800 时程序会提示 `GPU_FALLBACK` 并尝试 CPU。预检时若已经进入渲染后超时，程序会终止并打印阶段日志。

Astra 专用脚本使用项目的 `envs/runtime/cuda-cache/`。本地 Qwen 默认使用相同位置。将仓库和缓存挂在同一持久卷上即可跨任务复用。若本地 Qwen 需要单独指定持久缓存目录，可在启动运行脚本前执行以下命令。

```bash
export VC_CUDA_STORE="$HOME/.cache/vctools-cuda"
mkdir -p -m 700 "$VC_CUDA_STORE"
```

- `VC_CUDA_STORE` 需要绝对路径，目录权限为 700，路径不要经过符号链接。不设置时默认保存到项目的 `envs/runtime/cuda-cache/`。如果每次启动都复制项目到临时目录，务必显式指向持久卷。只使用本人可信的缓存。
- 预检前按 Blender 版本、GPU 计算能力、驱动版本和 PTX 文件摘要匹配快照并校验文件，恢复到本次运行独立的 CUDA 缓存。串行检查 `our_bmk/<run-id>/preflight.json`，并行检查各次尝试的 `preflight.json` 中的 `report.cuda_cache`。`source=cold` 表示没有匹配快照，`restored` 表示已恢复文件，实际是否复用还要看首次渲染耗时。`local` 表示本次运行目录已有缓存。缓存不可用时查看 `CUDA_CACHE` 日志。缓存与视频、轨迹及模型服务的提示词缓存相互独立。
- 个人缓存和已安装环境不随 Git 仓库发布。使用其他机器或新驱动后，首次渲染可能重新编译。

## 4. 从输入到输出

串行 Astra 由 `run_our_bmk.sh` 和 `run_our_bmk.py` 启动。针对本地 Qwen，`run_qwen_local.py` 负责调用 vLLM 和串行调度，`qwen_adapter.py` 转换模型回复并执行单个样例。两条路线共用 Harness 和 `run_our_bmk.py` 中的计时与发布检查。下表使用相对 `Video-Coder-RL/uni-agent/examples/video_coder/` 的路径，Python 模块均在 `video_coder_harness/` 内。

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
| 终渲 | 832×480，16 FPS，81 帧，16 samples，限时 7,200 秒。 |
| 渲染器 | 默认 Cycles CPU 8 线程，A800 模式 Cycles CUDA 配 6 个 CPU 线程，OIDN CPU 降噪，最大 4 次反弹。 |

## 5. 输出与排查

串行入口每例的根目录为 `our_bmk/<run-id>/<编号>/`，并行入口默认为 `sft_data/Astra/<run-id>/<编号>/attempt-001/`。任务详情在其下的 `run/tasks/openvid_<编号>/`。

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
