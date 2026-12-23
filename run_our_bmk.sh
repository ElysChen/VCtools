#!/bin/bash
set -euo pipefail
umask 077
# Only pass explicit API and input settings into the private runtime.
unset CDPATH
R="$(/usr/bin/dirname -- "$(/usr/bin/realpath -e -- "$0")")"
for name in $(compgen -e); do
    case "$name" in
        GPT_API_KEY|GPT_API_BASE|VC_MODEL|VC_OPENVID_ROOT|QWEN_API_KEY|QWEN_API_BASE|QWEN_MODEL|CUDA_VISIBLE_DEVICES) ;;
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
export VC_COLOR_ROOT="$R"
export HOME="$B/home" TMPDIR="$B/tmp" XDG_CACHE_HOME="$B/cache"
export PATH="$E/bin:/usr/bin:/bin" PYTHONPATH="$R/Video-Coder-RL/uni-agent/examples/video_coder"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export MSWEA_SILENT_STARTUP=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=3
cd "$R"
exec "$E/bin/python" -B -u "$R/run_our_bmk.py" "$@"
