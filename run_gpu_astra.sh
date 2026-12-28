#!/bin/bash
# Single-container Astra entry point. Run from the checkout on personal PFS.
set +x
set -euo pipefail
unset CDPATH
export PATH=/usr/bin:/bin
export -n GPT_API_KEY
cd "$(dirname "$(realpath -e -- "$0")")"
R=$PWD
usage() {
    cat <<'USAGE'
Usage: bash run_gpu_astra.sh [--check] [--key-stdin | --key-env] RUN_ID (01 [02 ...] | --all)
  --check      Validate paths, configuration and inputs offline. No key or rendering.
  --key-stdin  Receive one key from a private pipe (no command-line key).
  --key-env    Explicitly use the existing GPT_API_KEY for aihub-batch.prod.shu.team.
  --relay-port PORT  Use only the Pod's dedicated Batch loopback relay (job_astra.sh).
  Default      Prompt without echo on an interactive terminal.
  --all        Run 01 through 08 serially. Otherwise specify the exact IDs in order.
USAGE
}
fail() { printf 'Astra: %s\n' "$*" >&2; exit 2; }
check=0
source_mode=prompt
relay=()
while (( $# )); do
    case $1 in
        --help|-h) usage; exit 0 ;;
        --check) check=1 ;;
        --relay-port)
            (( $# >= 2 )) || fail "Missing loopback port"
            [[ $2 =~ ^[1-9][0-9]{3,4}$ ]] && (( 1024 <= $2 && $2 <= 65535 )) ||
                fail "Invalid loopback port"
            relay=(--batch-relay-port "$2")
            shift ;;
        --key-stdin|--key-env)
            [[ $source_mode == prompt ]] || fail "Choose one key source"
            source_mode=$1 ;;
        *) break ;;
    esac
    shift
done
(( $# >= 2 )) || { usage >&2; exit 2; }
run_id=$1
shift
[[ $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || fail "Invalid run ID"
if [[ $1 == --all && $# == 1 ]]; then set -- 01 02 03 04 05 06 07 08; fi
declare -A seen=()
for n in "$@"; do
    [[ $n =~ ^0[1-8]$ ]] || fail "Expected sample IDs 01 through 08"
    [[ ! -v "seen[$n]" ]] || fail "Duplicate sample $n"
    seen[$n]=1
done

# Do not inherit an earlier provider, dataset, cache or proxy from the login shell.
export VC_MODEL=openai/gpt-6.3-astra GPT_API_BASE=https://aihub-batch.prod.shu.team/v1
export VC_RENDER_DEVICE=GPU VC_CUDA_STORE="$R/envs/runtime/cuda-cache"
VC_OPENVID_ROOT=$(realpath -e -- "$R/../../our_input_vc")
export VC_OPENVID_ROOT
unset OPENAI_API_KEY OPENAI_BASE_URL OPENAI_API_BASE
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy NO_PROXY no_proxy
if [[ $source_mode != --key-env || $check == 1 ]]; then unset GPT_API_KEY; fi
out="$R/our_bmk/$run_id"
work="$R/envs/runtime/cache/cuda-$run_id"
log="$out.launcher.log"
for p in "$out" "$work" "$log" "$out.vllm.log"; do
    [[ ! -e $p && ! -L $p ]] || fail "Use a fresh run ID: $p already exists"
done
for p in "$R/our_bmk" "$R/envs/runtime"/{home,tmp,processes,cache,vision} \
         "$R/envs/CGUA/lib" "$R/envs/CGUA" "$R/envs/CGUA/components/vision"; do
    [[ -d $p && $(realpath -e -- "$p") == "$p" ]] || fail "Missing or linked directory: $p"
done
# Both venv and Conda launchers must resolve to the same CGUA Python.
py="$R/envs/CGUA/bin/python"
vision="$R/envs/CGUA/components/vision/bin/python"
[[ -x $py && $(realpath -e -- "$py") == "$R/envs/CGUA/bin/"* ]] || fail "Unexpected Python: $py"
[[ -x $vision && $(realpath -e -- "$vision") == "$(realpath -e -- "$py")" ]] || fail "Unexpected Python: $vision"
[[ -x envs/bpy-python && -r run_our_bmk.sh ]] || fail "Missing project launcher"
owner=$(stat -c '%u:%g' "$R/our_bmk")
if [[ -e $VC_CUDA_STORE || -L $VC_CUDA_STORE ]]; then
    [[ -d $VC_CUDA_STORE && ! -L $VC_CUDA_STORE && $(stat -c %a "$VC_CUDA_STORE") == 700 ]] ||
        fail "Expected private project CUDA cache"
fi
if (( EUID == 0 )); then
    [[ $owner != 0:* && $(stat -c %a "$R/our_bmk") == 700 ]] ||
        fail "Expected a private, developer-owned PFS our_bmk directory"
fi
printf 'Astra %s | %s/responses | GPU | serial %s\nInputs: %s\nOutputs: %s\nPFS owner: %s\n' \
       "$VC_MODEL" "$GPT_API_BASE" "$*" "$VC_OPENVID_ROOT" "$out" "$owner"
env -i PATH="$PATH" VC_OPENVID_ROOT="$VC_OPENVID_ROOT" "$R/envs/CGUA/bin/python" -IB - "$@" <<'PY'
from pathlib import Path
import sys, yaml
code = Path.cwd() / "Video-Coder-RL/uni-agent/examples/video_coder"
sys.path.insert(0, str(code))
from video_coder_harness.tasks import benchmark_record
model = yaml.safe_load((code / "configs/gpt_local.yaml").read_text())["model"]
if (model["model_name"], model["model_kwargs"]["api_base"], model["model_kwargs"]["reasoning_effort"]) != (
    "${VC_MODEL}", "${GPT_API_BASE}", "high"
):
    raise SystemExit("Unexpected Astra configuration")
for number in sys.argv[1:]:
    benchmark_record(number)
print("Inputs valid. Reasoning effort: high")
PY
if (( check )); then echo "Offline check complete"; exit 0; fi

case $source_mode in
    --key-stdin)
        [[ ! -t 0 ]] || fail "Use a private pipe for --key-stdin"
        IFS= read -r GPT_API_KEY || fail "No key on stdin" ;;
    --key-env) : ;;
    prompt)
        [[ -t 0 ]] || fail "Use --key-stdin for a non-interactive job"
        IFS= read -rs -p 'Astra gateway API key (hidden): ' GPT_API_KEY
        printf '\n' ;;
esac
[[ -n ${GPT_API_KEY:-} && ! $GPT_API_KEY =~ [[:space:]] ]] || fail "Missing or invalid key"

# Reserve the log exclusively. run_our_bmk.py must create the run directory itself.
( set -o noclobber; : > "$log" ) || fail "Run ID already reserved"
handover() {
    local rc=$?
    trap - EXIT
    unset GPT_API_KEY
    if [[ -d $out && ! -L $out && ! -e $out/launcher.log ]]; then
        mv -T -- "$log" "$out/launcher.log" || rc=1
    fi
    if (( EUID == 0 )); then
        for path in "$out" "$work" "$log"; do
            if [[ -e $path && ! -L $path ]]; then
                chown -hR -P -- "$owner" "$path" || rc=1
            fi
        done
    fi
    exit "$rc"
}
trap handover EXIT
echo "Live batch log: $log"
# Restrict the child's environment to this checkout and the assigned CUDA device.
GPT_API_KEY="$GPT_API_KEY" bash "$R/run_our_bmk.sh" "${relay[@]}" --run-id "$run_id" "$@" 2>&1 | tee -a -- "$log"
