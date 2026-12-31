#!/usr/bin/env bash
# Run inside the allocated training environment. Does not submit jobs or start inference.
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python_bin=${PYTHON:-python}
nodes=${NNODES:-1}
gpus=${NPROC_PER_NODE:?set NPROC_PER_NODE to the GPU count per node}
if [[ "$nodes" == 1 ]]; then
  rendezvous=(--standalone)
else
  rendezvous=(--nnodes "$nodes" --node-rank "${NODE_RANK:?}" --master-addr "${MASTER_ADDR:?}" --master-port "${MASTER_PORT:?}")
fi
exec "$python_bin" -B -m torch.distributed.run "${rendezvous[@]}" --nproc-per-node "$gpus" --module sft.train "$@"
