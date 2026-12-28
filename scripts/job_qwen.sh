#!/bin/bash
# Single A800, one loopback vLLM for the whole batch.
set -euo pipefail
unset CDPATH OPENAI_API_KEY GPT_API_KEY HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy PYTHONPATH
cd "$(dirname "$(realpath -e -- "$0")")/.."
usage() { echo 'Usage: bash scripts/job_qwen.sh [--check] RUN_ID 01 [02 ...]'; }
fail() { echo "Qwen: $*" >&2; exit 2; }
check=0
case ${1:-} in
    --help|-h) usage; exit 0 ;;
    --check) check=1; shift ;;
esac
(( $# >= 2 )) || { usage >&2; exit 2; }
run=$1
shift
[[ $run =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || fail 'Invalid run ID'
declare -A seen=()
for n in "$@"; do
    [[ $n =~ ^0[1-8]$ ]] || fail 'Expected sample IDs 01 through 08'
    [[ ! -v "seen[$n]" ]] || fail "Duplicate sample $n"
    seen[$n]=1
done

out="$PWD/our_bmk/$run"
cache="$PWD/envs/runtime/cache/cuda-$run"
log="$out.vllm.log"
envdir="$PWD/envs/CGUA"
model="$PWD/envs/runtime/models/Qwen3.8-27B"
for p in "$PWD/our_bmk" "$PWD/envs/runtime"/{cache,home,tmp,processes,vision} "$model"; do
    [[ -d $p && $(realpath -e -- "$p") == "$p" ]] || fail "Missing or linked directory: $p"
done
for p in "$out" "$cache" "$log" "$out.launcher.log"; do
    [[ ! -e $p && ! -L $p ]] || fail "Use a fresh run ID: $p already exists"
done
owner=$(stat -c '%u:%g' our_bmk)
[[ $owner != 0:* && $(stat -c %a our_bmk) == 700 ]] || fail 'Expected private developer-owned our_bmk (700)'
for py in "$envdir"/components/{vision,inference}/bin/python; do
    [[ -x $py && $(realpath -e "$py") == "$(realpath -e "$envdir/bin/python")" ]] || fail "Check CGUA: $py"
done
[[ -x envs/bpy-python && -f run_qwen_local.py ]] || fail 'Missing project launcher'
export VC_CUDA_STORE="$PWD/envs/runtime/cuda-cache"
"$envdir/bin/python" -IB - "$model" "$@" <<'PY'
import json, os, sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / "Video-Coder-RL/uni-agent/examples/video_coder"))
os.environ["VC_OPENVID_ROOT"] = str(root.parent.parent / "our_input_vc")
from video_coder_harness.tasks import benchmark_record
for n in sys.argv[2:]:
    benchmark_record(n)
model = Path(sys.argv[1])
shards = set(json.loads((model / "model.safetensors.index.json").read_text())["weight_map"].values())
if not shards:
    sys.exit("Empty Qwen weight index")
for name in shards | {"config.json", "tokenizer.json", "preprocessor_config.json", "chat_template.jinja"}:
    p = model / name
    if p.parent != model or not p.is_file() or not os.access(p, os.R_OK) or not p.stat().st_size:
        sys.exit(f"Missing or invalid model file: {p}")
print("Qwen inputs valid:", *sys.argv[2:], "| weight shards:", len(shards))
PY
if (( check )); then echo "Offline check complete"; exit 0; fi

nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
"$envdir/bin/python" -IB -c 'import socket; socket.socket().bind(("127.0.0.1", 8000))'
( set -o noclobber; : > "$log" ) || fail 'Run ID already reserved'
server= worker= scratch=
stop() {
    local pid=$1
    [[ -n $pid ]] && kill -TERM -- "-$pid" 2>/dev/null || return 0
    for ((j=0; j<20; j++)); do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || :
    wait "$pid" 2>/dev/null || :
}
finish() {
    rc=$?
    trap - EXIT
    trap '' INT TERM
    set +e
    stop "$worker"
    stop "$server"
    if [[ -n $scratch ]]; then rm -rf -- "$scratch" || rc=1; fi
    if (( EUID == 0 )); then
        for p in "$out" "$cache" "$log"; do
            if [[ -e $p && ! -L $p ]]; then chown -hR -P -- "$owner" "$p" || rc=1; fi
        done
    fi
    echo "HANDOVER $run rc=$rc"
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
scratch=$(mktemp -d "$PWD/envs/runtime/tmp/vllm-$run.XXXXXXXX")
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HOME="$scratch" XDG_CACHE_HOME="$scratch/cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PATH="$envdir/components/inference/bin:$PATH"

# Reserve some GPU memory for Cycles.
setsid "$envdir/components/inference/bin/python" -Bu -m vllm.entrypoints.openai.api_server \
    --model "$model" --served-model-name Qwen/Qwen3.8-27B \
    --host 127.0.0.1 --port 8000 --dtype bfloat16 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.86 --max-model-len 73728 --max-num-seqs 1 \
    --max-num-batched-tokens 4096 --enforce-eager --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":9,"video":0}' --skip-mm-profiling \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --chat-template-content-format openai --enable-prompt-tokens-details >>"$log" 2>&1 &
server=$!
for ((i=0; i<240; i++)); do
    if ! kill -0 "$server" 2>/dev/null; then tail -50 "$log"; exit 1; fi
    if curl -qfs --noproxy '*' --max-time 3 http://127.0.0.1:8000/v1/models | grep -qF 'Qwen/Qwen3.8-27B'; then break; fi
    sleep 5
done
if (( i == 240 )); then tail -25 "$log"; exit 1; fi
echo "VLLM_READY samples=$* output=$out"
setsid "$envdir/bin/python" -IBu run_qwen_local.py --run-id "$run" "$@" &
worker=$!
wait "$worker"
worker=
