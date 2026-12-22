#!/usr/bin/env bash
# Build an isolated Linux environment from the two Conda locks and the pip lock.
set -euo pipefail
umask 077
unset CDPATH GPT_API_KEY OPENAI_API_KEY GPT_API_BASE PYTHONHOME PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH
root="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
cd "$root"
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo 'Requires Linux x86_64.' >&2; exit 1; }
command -v conda >/dev/null || { echo 'Install Conda and put conda on PATH.' >&2; exit 1; }
[[ -x /usr/bin/ffprobe && -x /usr/bin/ffmpeg ]] || { echo 'Install the system ffmpeg package.' >&2; exit 1; }
[[ "$root" != *[[:space:]]* && "$root" != *:* ]] || { echo 'Use a project path without spaces or colons.' >&2; exit 1; }
for path in envs envs/vcColor envs/blender-libs envs/runtime envs/checks our_bmk; do
    [[ ! -L "$path" ]] || { echo "Unexpected link: $path" >&2; exit 1; }
done
b="$root/envs/runtime"
mkdir -p "$b"/{home,cache,tmp,pkgs,pip,processes} our_bmk envs/checks
export CONDA_PKGS_DIRS="$b/pkgs" PIP_CACHE_DIR="$b/pip" TMPDIR="$b/tmp" XDG_CACHE_HOME="$b/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
for name in vcColor blender-libs; do
    prefix="$root/envs/$name"
    if [[ ! -e "$prefix" ]]; then
        conda create --yes --copy --no-default-packages --prefix "$prefix" --file "$root/envs/$name.linux-64.lock.txt"
    elif [[ ! -f "$prefix/conda-meta/history" ]]; then
        echo "Incomplete environment at $prefix. Use a fresh checkout." >&2
        exit 1
    fi
done
p="$root/envs/vcColor/bin/python"
"$p" -I -B -c 'import sys,ctypes; assert sys.version_info[:2]==(3,11); ctypes.CDLL("libseccomp.so.2")'
if ! "$p" -I -B -c 'from importlib.metadata import version; assert version("bpy")=="4.5.14"' 2>/dev/null; then
    "$p" -I -B envs/install_bpy.py
fi
"$p" -I -B -m pip install -r envs/requirements.lock.txt
"$p" -I -B -m pip check
chmod u+x run_our_bmk.sh envs/{bpy-python,check.sh} Video-Coder-RL/uni-agent/examples/video_coder/bin/{check_script,run_blender}
echo 'Installed. Next run bash envs/check.sh quick.'
