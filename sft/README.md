# VCtools 多模态 SFT

在仓库根目录执行。独立入口从已完成的 Astra 采集目录构造数据，训练学生 Qwen3.8-27B。运行推理不需要安装本目录的依赖。训练不调用 Bash 工具、Astra、vLLM 或 Blender。

## 1. 环境

只做数据准备时，可以使用已有且版本匹配的推理 Python。训练使用独立的 Python 3.11 环境。以下安装示例假设 Linux、CUDA 12.8 和相容驱动，路径按部署选择。请在有足够空间的训练环境执行，不要在现有 CGUA 中安装。

```bash
python3.11 -m venv "$HOME/venvs/vctools-sft"
export PYTHON="$HOME/venvs/vctools-sft/bin/python"
"$PYTHON" -m pip install --upgrade pip setuptools wheel
"$PYTHON" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
"$PYTHON" -m pip install -r sft/requirements-train.txt
"$PYTHON" -m pip check
```

在同一个 Bash 会话中设置路径。若只做离线准备且已有本地推理环境，可改用 `export PYTHON="$PWD/envs/CGUA/components/inference/bin/python"`。模型目录应含原始模板、processor、tokenizer、配置和分片权重。环境或模板指纹变化后需要在训练环境中重新构建索引。

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MODEL="$PWD/envs/runtime/models/Qwen3.8-27B"
DATA="$PWD/outputs/sft/datasets/v0"
RUN="$PWD/outputs/sft/runs/v0-agent"
# 执行下一节前，显式设置 ASTRA_RUN 指向已完成的采集批次根目录
```

## 2. 导出和索引

```bash
"$PYTHON" -B -m sft.export_turns --run "${ASTRA_RUN:?set ASTRA_RUN}" \
  --output "$DATA" --seed 42 --val-ratio 0.1
"$PYTHON" -B -m sft.build_index --data "$DATA" --model "$MODEL" --source agent
"$PYTHON" -B -m sft.train --model "$MODEL" --data "$DATA" \
  --mode agent_only --check-data --check-world-size 32
```

- `--run` 可重复。每批需有 `collection_index.jsonl`、`dataset_manifest.jsonl`、已交接的状态、产物校验信息及逐轮文件。`--output` 必须是新目录。下一版可用 `--splits "$DATA/splits.jsonl"` 锁定旧分组，同时重新明确列出要合并的各批次。分组优先使用视频 ID，否则用首帧内容哈希。跨版本的别名和语义重复需要额外复核。
- 先看 `manifest.json`、`splits.jsonl`、`rejects.jsonl`。动作目标默认去掉非零返回和异常轮次，正常结束的提交保留。后续输入仍保留真实的错误反馈。输入取当时的图文请求，与 `traj.json` 的上下文快照交叉校验，过滤教师内部推理。图片按内容去重，工具图片留在 `role=tool`。验收通过只代表技术条件满足，视频质量另行筛选。
- `agent/{train,val}.jsonl` 最后一条消息为本轮动作。`images/` 下的图片按行内引用顺序加载。`*.index.jsonl` 含原始行字节位置、校验值、目标长度和总长。只有当前 assistant 的可见说明、完整调用和结束符参与监督。总长默认不超过 73,728，最多 9 图。默认给动作留满 16,384 个生成位置，过长样本单列，不截断。
- 检查 `agent/index_report.json` 和 `agent/index_rejects.jsonl`。全量编码在建索引阶段完成。`--check-data` 检查索引指纹、权重文件存在性、各非空分组最长一行和两轮抽样计划，不加载权重。`--check-world-size` 只模拟数据并行规模，不申请 GPU。重建索引会替换当前来源的索引和报告，请勿与训练并行操作同一版本。

## 3. 可选的通用数据

有通用数据后再执行这一节。源 JSONL 每行有稳定 ID、问题、按顺序放在问题前的图片和实际答案。图片路径相对 JSONL 所在目录。`split` 默认 train，可以提供 val。同一 ID 不可重复，同源分组、相同图像不可跨通用集的训练和验证分区。跨数据集、外部评测集和近重复仍需在导入前排查。

```json
{"id":"qa-001","group_id":"scene-a","split":"train","mode":"answer","images":["images/a.png"],"question":"图中的物体是什么颜色？","answer":"红色。"}
```

```bash
"$PYTHON" -B -m sft.general --data "$DATA" --input "${QA_FILE:?set QA_FILE}"
"$PYTHON" -B -m sft.build_index --data "$DATA" --model "$MODEL" --source general
"$PYTHON" -B -m sft.train --data "$DATA" --model "$MODEL" \
  --mode joint --check-data --check-world-size 32
```

导入器拒绝覆盖已有 `general/`。标准答案仅监督答案和结束符。原生思考续写使用 `mode=native`，给出 `reasoning_effort`（low、medium 或 xhigh）、`processor_sha256`、`prompt_sha256` 以及 `answer_ids`。这些 ID 应为同一处理器生成前缀 `<think>\n` 之后的完整续写，含思考闭合标记、答案、`<|im_end|>`。生成数据时由 `qwen_format.load_processor` 的 `sft_sha256` 和 `native_prompt(row, root, processor)` 的第二个返回值记录两项指纹。后者使用标准化的通用输入行、图像内容及展开后的 token。不得给其他模型的续写补填指纹。这里只接收已有数据，不生成推理文本。

## 4. GPU 启动及恢复

先根据可用显存和序列长度在已分配的 GPU 环境中测试。以下参数演示单机 8 卡、微批 1、累积 8 的启动方式，未验证该规模能容纳 27B 全参训练。多机时在每一台节点上运行同一个启动脚本，传入相同的 `NNODES`、`NPROC_PER_NODE`、`MASTER_ADDR`、`MASTER_PORT` 和不同的零基 `NODE_RANK`，共享数据与输出目录。例如 4 机各 8 卡时将累积调为 2。这里的启动脚本不向平台提交任务。

```bash
export NPROC_PER_NODE=8 NNODES=1
MODE=agent_only   # 通用数据已准备好时可换 joint，并给 RUN 换新目录
ARGS=(--data "$DATA" --model "$MODEL" --mode "$MODE" --grad-accum 8)
bash sft/scripts/run_sft.sh "${ARGS[@]}" --output "$RUN-smoke" --smoke
# 仅在前一条单步验证成功且资源足够时，单独执行正式训练
bash sft/scripts/run_sft.sh "${ARGS[@]}" --output "$RUN"
# 若上次正式训练中断且已有 resume.json，改用以下命令
# bash sft/scripts/run_sft.sh "${ARGS[@]}" --output "$RUN" --resume
```

- `--smoke` 执行一次真实更新，检查损失、梯度、冻结视觉和输出层抽样权重，写指标，不保存模型。正式训练和单步检查必须使用不同的新目录。
- 默认配置见 `configs/qwen38_27b.yaml` 和 `configs/zero2.yaml`。支持 `--config` 指定副本，除 `zero_config` 相对 YAML 文件外，其余路径从仓库根目录解析。启用 BF16、SDPA、非重入梯度检查点、冻结视觉、其余全参、AdamW、ZeRO-2、2 轮、学习率 1e-5、3% 预热和 cosine。
- 全局批量为卡数 × 每卡微批 × 累积步数。`agent_only` 的动作权重为 1。`joint` 需要两类索引，`general_sample_fraction` 和 `general_loss_weight` 默认各 0.5。抽样比例必须能对应整数行。每次更新分来源用全局目标 token 总数归一化。每个 epoch 覆盖全部动作，末批补齐，通用数据耗尽再洗牌，重复统计见 `metrics.jsonl`。
- 每半个 epoch 按完整更新边界做验证和续训保存。`run.json` 固定配置及数据指纹，`states/` 存模型、优化器和各进程随机状态，学习率及采样由已完成步数恢复。`resume.json` 指向完整状态。默认发布新状态后轮换上一个同任务且标记完整的状态，`keep_all_states: true` 可保留全部。需预留至少两份完整断点的同时存储空间，27B 全参单份可能数百 GB。先检查显存、主机内存及存储配额。只从自己信任的目录恢复。最终 `model/` 为独立 Hugging Face 模型，未替换任何推理配置或原始权重。

## 5. 离线评估与测试

训练中的验证 NLL 按各来源单独统计。若已有验证集预测，按索引中的 `id` 提供 JSONL，每行 `text` 为解码出的可见说明及 Qwen 模板格式的工具调用。缺失计入分母，报告 Bash 格式通过率和命令完全一致率。脚本不执行生成的命令。命令完全一致率不能代表视频质量。

```bash
"$PYTHON" -B -m sft.evaluate --data "$DATA" --predictions predictions.jsonl --review review.jsonl
# 可选设置 SFT_TEST_QWEN_REQUEST 为一份既有本地 Qwen 的 input/request.json
SFT_TEST_MODEL="$MODEL" "$PYTHON" -B -m unittest discover -s sft/tests -v
```

测试仅用 CPU。含一项随机初始化的微型 Qwen 前向、反向和参数更新，使用合成数据，不读取 27B 模型参数。真实 GPU、DeepSpeed 恢复以及端到端视频效果需要另行验证。
