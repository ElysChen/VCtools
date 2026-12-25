#!/bin/bash
set -euo pipefail
# Only pass explicit API and input settings into the private runtime.
unset CDPATH
R="$(/usr/bin/dirname -- "$(/usr/bin/realpath -e -- "$0")")"
for name in $(compgen -e); do
    case "$name" in
        GPT_API_KEY|GPT_API_BASE|VC_MODEL|VC_RENDER_DEVICE|VC_CUDA_STORE|CUDA_VISIBLE_DEVICES|VC_OPENVID_ROOT) ;;
        *) export -n "$name" ;;
    esac
done
export PATH=/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8
E="$R/envs/vcColor"
B="$R/envs/runtime"
[[ -x "$E/bin/python" ]] || { echo "Run bash envs/install.sh first" >&2; exit 1; }
for dir in "$E" "$R/envs/blender-libs" "$B"/{home,tmp,cache,processes} "$R/our_bmk"; do
    [[ -d "$dir" && "$(realpath -e -- "$dir")" == "$dir" ]] || { echo "Unexpected directory: $dir" >&2; exit 1; }
done
[[ "$(realpath -e -- "$E/bin/python")" == "$E"/bin/* ]] || exit 1
if [[ "${1:-}" != --help && "${1:-}" != -h ]]; then
    : "${GPT_API_KEY:?Set GPT_API_KEY in this session first}"
    : "${GPT_API_BASE:?Set GPT_API_BASE to your trusted HTTPS endpoint}"
    : "${VC_MODEL:?Set VC_MODEL to openai/<model-id>}"
fi
export OPENAI_API_KEY="${GPT_API_KEY:-}"
unset GPT_API_KEY
export GPT_API_BASE VC_MODEL
export VC_COLOR_ROOT="$R"
export HOME="$B/home" TMPDIR="$B/tmp" XDG_CACHE_HOME="$B/cache"
export PATH="$E/bin:/usr/bin:/bin" PYTHONPATH="$R/Video-Coder-RL/uni-agent/examples/video_coder"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export MSWEA_SILENT_STARTUP=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=3
cd "$R"
exec "$E/bin/python" -B -u "$R/run_our_bmk.py" "$@"
