# VCtools v2

从文字和一张首帧图生成 Blender 3D 动画，使用 CPU 或 A800 渲染 81 帧、16 FPS 的 H.264 视频，时长 5.0625 秒。

[安装、最小示例、运行命令与架构说明](use_readme.md)

## 在 A800 上提交任务

先按 [使用说明第 1、2 节](use_readme.md) 安装 CGUA、准备输入。以下命令适用于 SS-MLP 的 `a800/aq` 队列。在开发机的项目根目录打开 Bash，先做公共准备，再选一个模型。每次提交一个单卡任务，按给定顺序串行处理样例。两条路线均启用提示词增强，每例最多 40 轮编程。

| 入口 | 推理方式 | GPU、CPU、主机内存 | 需要准备 |
|---|---|---|---|
| [job_qwen.sh](scripts/job_qwen.sh) | 同一容器启动 Qwen3.8-27B BF16，Chat Completions，关闭 thinking | 1 张 A800、6 核、64 GiB | 本地权重，无需 API Key |
| [job_astra.sh](scripts/job_astra.sh) | Astra high，Batch 网关的 Responses API | 1 张 A800、6 核、32 GiB | 有该网关和模型权限的密钥，启动后隐藏输入一次 |

需要同时采集多个 Astra 样例时，请参阅[并行入口与监控](use_readme.md#在一个-a800-任务内并行采集-astra-轨迹)。

### 公共准备

示例假设个人 PFS 挂载根目录是开发机的 `$HOME`，任务容器挂载到相同绝对路径。项目、`envs/CGUA`、`envs/runtime` 和 `../../our_input_vc` 都要在挂载范围内。若挂载根目录不同，请修改 `PFS_ROOT`。平台镜像提供系统和驱动环境，脚本从 PFS 使用已经安装的 CGUA。任务运行期间不要移动仓库、切换分支或替换环境。

```bash
# 首次使用先执行 ssmlp login --no-browser
ssmlp whoami
ssmlp queue info -c a800 -q aq
ssmlp node list a800 -q aq

ROOT=$(pwd -P)
PFS_ROOT=$(realpath "$HOME")
WORKDIR=$(realpath --relative-to="$PFS_ROOT" "$ROOT")
printf 'PFS workdir = %s\n' "$WORKDIR"
stat -c '%U:%G %a %n' our_bmk
IMAGE=ccr-2jcv050f-vpc.cnc.bj.baidubce.com/image-hub/ss-vidu:v2.2.5
COMMON=(-c a800 -q aq -n 1 -p normal --gpu 1 --cpu 6 -i "$IMAGE"
        --no-resubmit --pfs --pfs-workdir "$WORKDIR")
```

确认 `WORKDIR` 没有越出个人 PFS，`our_bmk` 归开发机本人所有且权限为 `700`。每批使用新 `RUN`，样例编号从 `01` 至 `08` 选取，保留前导零且不重复。下面的 `--check` 在开发机离线检查文件和输入，`--dry-run` 到平台预览。只有两步都通过，预览中工作路径、镜像、命令、单副本和资源正确，同一节点有余量时，才执行所选路线的正式提交。队列模板另附 1 RDMA，自动选节点，`normal` 可能触发平台抢占。

### 提交本地 Qwen

先按 [使用说明第 3 节](use_readme.md) 下载权重至 `envs/runtime/models/Qwen3.8-27B/`。下面以 02、03、04 为例。只跑一个时改成 `IDS=(01)`。

```bash
RUN="qwen_$(date +%Y%m%d_%H%M%S)"
IDS=(02 03 04)
ARGS=("${COMMON[@]}" -j vc-qwen --mem 64)
CMD=(bash scripts/job_qwen.sh "$RUN" "${IDS[@]}")
bash scripts/job_qwen.sh --check "$RUN" "${IDS[@]}" &&
  ssmlp submit "${ARGS[@]}" --dry-run -- "${CMD[@]}"
```

核对预览后，在原 Bash 会话执行一次。

```bash
ssmlp submit "${ARGS[@]}" --no-log -- "${CMD[@]}"
```

容器先启动仅监听 `127.0.0.1:8000` 的 vLLM，看到 `VLLM_READY` 后自动调用 `run_qwen_local.py`。无需手动启动第二个服务。Blender 预检和图文工具自检通过后会出现 `LOCAL_TOOL_IMAGES_OK` 和 `START 02`。服务日志在 `our_bmk/$RUN.vllm.log`。任务结束时停止本次 vLLM，清理临时缓存，保留日志和持久 CUDA 缓存。

### 提交 Astra

目标为 `https://aihub-batch.prod.shu.team/v1/responses`。仍逐轮调用模型，会发送输入图片、文字、交互历史及预览图并产生用量。默认只尝试直连。若网络策略允许使用开发机专用中继，在下方将 `ROUTE=()` 改为 `ROUTE=(--allow-relay)`。启用后仍先直连，只有连接失败才等待中继。

```bash
RUN="astra_$(date +%Y%m%d_%H%M%S)"
IDS=(01)
ROUTE=()
ARGS=("${COMMON[@]}" -j vc-astra --mem 32)
CMD=(bash scripts/job_astra.sh "${ROUTE[@]}" "$RUN" "${IDS[@]}")
bash scripts/job_astra.sh --check "${ROUTE[@]}" "$RUN" "${IDS[@]}" &&
  ssmlp submit "${ARGS[@]}" --dry-run -- "${CMD[@]}"
```

核对预览后提交一次，记下任务 ID 并查看日志。

```bash
ssmlp submit "${ARGS[@]}" --no-log -- "${CMD[@]}"
read -rp 'Astra job ID: ' JOB
ssmlp job info "$JOB" -c a800 --no-collect
ssmlp job logs "$JOB" --tail 30
```

**出现 `NEED_RELAY` 时**，在 10 分钟内从原开发机终端执行下列命令。直连已出现 `KEY_READY` 时跳过本段。开发机需能直连 Batch 网关，安装有 OpenSSL 和 tmux，容器能访问其内网临时高端口。选择集群能访问的开发机内网 IPv4。

```bash
ip -4 -brief address
read -rp 'Developer private IPv4: ' DEV_IP
tmux new-session -d -s "$RUN" -c "$ROOT" bash scripts/job_astra.sh --relay "$RUN" "$DEV_IP"
ssmlp job logs "$JOB" --tail 30
```

中继只连接 `aihub-batch.prod.shu.team:443`，两端通过个人 PFS 的私有目录 `our_bmk/.relay-$RUN` 交接短期客户端证书及私钥，使用双向 TLS。容器只在回环高端口接受该域名的 CONNECT，保留网关 HTTPS 证书校验。无需修改 hosts 或设置全局代理。开发机需保持在线，正常退出时中继自动清理，最长运行 48 小时。可用 `tmux attach -t "$RUN"` 查看中继，按 Ctrl+B 再按 D 离开并保留会话。

**出现 `KEY_READY` 时**，在原开发机终端执行下列命令。核对是本人本次任务，保留交互式 TTY。仅在 `Astra gateway API key (hidden):` 提示后粘贴密钥本身并回车。不要把密钥写进提交命令、环境参数、脚本或 PFS 文件。

```bash
ssmlp job exec -p worker-0 "$JOB" -- bash "$ROOT/scripts/job_astra.sh" --send-key "$RUN"
ssmlp job logs "$JOB" --tail 30
```

密钥通过同一容器中的私有 Unix 套接字交接。自首次 `KEY_READY` 起共等待 10 分钟，最多输入 3 次。若 `MODEL_LIST_AUTH` 为 401 或 403 且再次出现 `KEY_READY`，重新执行上面的 `job exec`。200 表示 `/v1/models` 认证成功，实际模型权限以 Responses 调用为准。通过后自动调用 `run_gpu_astra.sh`。运行中批次日志在 `our_bmk/$RUN.launcher.log`，正常收尾后移到 `our_bmk/$RUN/launcher.log`。

### 查看进度与结果

```bash
# 若提交时断连，先按任务名、创建时间和启动命令查重，避免重复提交
ssmlp job list -c a800 -q aq -d
read -rp 'Job ID: ' JOB
ssmlp job info "$JOB" -c a800 --no-collect
ssmlp job logs "$JOB" --tail 30

# 样例启动后查看日志，结束后查看耗时、轨迹和成片
N=${IDS[0]}
D="our_bmk/$RUN/$N"
tail -n 30 "$D/run.log"
cat "$D/timing.json"
ls -l "$D/run/tasks/openvid_$N/traj.json" "$D/output.mp4"
```

`START` 表示样例开始，轨迹随编程推进写入。`output.mp4` 仅在验收通过后发布。详情见 [输出与排查](use_readme.md#5-输出与排查)。

结果直写 PFS。若容器以 root 运行，部分文件在运行中可能无法从开发机读取。两个入口退出时都按 `our_bmk` 的 UID/GID 对本批结果、日志和独立 CUDA 工作缓存执行 `chown`，不递归更改仓库或共享权重。强制终止可能跳过收尾。若已确认任务终止且对应中继仍在，执行 `tmux send-keys -t "$RUN" C-c` 关闭本次中继。
