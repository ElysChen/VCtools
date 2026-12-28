#!/usr/bin/env bash
# One project-local Conda prefix, with two isolated Python standard-library venvs.
set -euo pipefail
unset CDPATH GPT_API_KEY OPENAI_API_KEY PYTHONHOME PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH
root="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
cd "$root"
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo 'Requires Linux x86_64.' >&2; exit 1; }
command -v conda >/dev/null || { echo 'Add conda to PATH first.' >&2; exit 1; }
for cmd in curl sha256sum tar ffmpeg ffprobe; do command -v "$cmd" >/dev/null; done
[[ -x /usr/bin/ffprobe && -x /usr/bin/ffmpeg ]] || { echo 'Install the system ffmpeg package.' >&2; exit 1; }
[[ "$root" != *[[:space:]]* && "$root" != *:* ]] || { echo 'Unexpected checkout path.' >&2; exit 1; }

prefix="$root/envs/CGUA"
vision="$prefix/components/vision"
inference="$prefix/components/inference"
b="$root/envs/runtime"
z="$b/vision"
for path in envs "$prefix" "$prefix/components" "$vision" "$inference" "$b" "$z" envs/checks our_bmk; do
    [[ ! -L "$path" ]] || { echo "Unexpected link: $path" >&2; exit 1; }
done
mkdir -p "$b"/{home,cache,tmp,pkgs,pip,processes,models} "$z"/{home,tmp,cache,src,weights} envs/checks
if [[ ! -d our_bmk ]]; then mkdir -m 700 our_bmk; fi
export CONDA_PKGS_DIRS="$b/pkgs" PIP_CACHE_DIR="$b/pip" TMPDIR="$b/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
if [[ ! -e "$prefix" ]]; then
    conda create --yes --copy --no-default-packages -p "$prefix" --file envs/CGUA.linux-64.lock.txt
fi
p="$prefix/bin/python"
[[ -f "$prefix/conda-meta/history" && -x "$p" ]] || { echo "Incomplete Conda prefix: $prefix" >&2; exit 1; }
"$p" -IB -c 'import sys; assert sys.version_info[:3] == (3,11,18)'
if ! "$p" -IB -c 'from importlib.metadata import version; assert version("bpy")=="4.5.14"' 2>/dev/null; then
    "$p" -IB envs/install_bpy.py
fi
"$p" -IB -m pip install --no-deps -r envs/requirements.lock.txt
"$p" -IB -m pip check

# Use the main pip to provision even a pip-free venv. Do not inherit the main NumPy.
for component in "$vision" "$inference"; do
    if [[ ! -e "$component" ]]; then
        "$p" -IB -m venv --without-pip "$component"
    fi
    [[ -f "$component/pyvenv.cfg" && "$component/bin/python" -ef "$p" ]] ||
        { echo "Unexpected venv: $component" >&2; exit 1; }
done
v="$vision/bin/python"
mapfile -t build_tools < <(grep -E '^(pip|setuptools|wheel|packaging)==' envs/vision.requirements.lock.txt)
mapfile -t cpu_torch < <(grep -E '^(torch|torchvision)==' envs/vision.requirements.lock.txt)
"$p" -IB -m pip --python "$v" install --no-deps "${build_tools[@]}"
"$v" -IB -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps \
    "${cpu_torch[@]}"
"$v" -IB -m pip install --no-build-isolation --no-deps -r envs/vision.requirements.lock.txt

fetch() {
    local url="$1" file="$2" digest="$3"
    if [[ ! -f $file ]]; then
        curl -qfLsS --retry 3 "$url" -o "$file.part"
        echo "$digest  $file.part" | sha256sum -c -
        mv -- "$file.part" "$file"
    else
        echo "$digest  $file" | sha256sum -c -
    fi
}
fetch_source() {
    local name="$1" repo="$2" commit="$3" digest="$4"
    fetch "https://codeload.github.com/$repo/tar.gz/$commit" "$z/$name.tar.gz" "$digest"
    if [[ ! -d "$z/src/$name" ]]; then
        local tmp
        tmp=$(mktemp -d "$z/src/.unpack-XXXXXXXX")
        tar -xzf "$z/$name.tar.gz" --strip-components=1 -C "$tmp"
        mv -- "$tmp" "$z/src/$name"
    fi
}
fetch_source sam2 facebookresearch/sam2 2b90b9f5ceec907a1c18123530e92e794ad901a4 1f2fbfad3ffa38110368abac76c6ef9df9c282a66d5c2807bc94abf4d2fb30f8
fetch_source MoGe microsoft/MoGe 7ff472ddecc2f05fa2efc5396337b3e0de5f7247 d3679194a3ed08e42d0b56dc4e5d4663c2c13dca403255454dd127003aa66d2d
fetch_source utils3d-moge EasternJournalist/utils3d-moge 62f09d58509485564e24d5d9f6aac9ee9ebc0c37 a6917f2e641b1221daf2e2df06f4605e1754defa07abf4059fc514ddbebffc68
export SAM2_BUILD_CUDA=0
if ! "$v" -IB -c 'from importlib.metadata import version; assert version("SAM-2")=="1.0" and version("utils3d-moge")=="1.7"' 2>/dev/null; then
    "$v" -IB -m pip install --no-build-isolation --no-deps "$z/src/sam2" "$z/src/utils3d-moge"
fi
"$v" -IB -m pip check
fetch https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt \
    "$z/weights/sam2.pt" 6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38
fetch https://huggingface.co/microsoft/moge-2-vits-normal/resolve/3e105a1bb4e1b8e432f7533703854b9397fd8905/model.pt \
    "$z/weights/moge.pt" 79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc

"$p" -IB -m pip --python "$inference/bin/python" install --no-deps -r envs/inference.requirements.lock.txt
"$p" -IB -m pip --python "$inference/bin/python" check
chmod u+x run_our_bmk.sh envs/{bpy-python,check.sh} Video-Coder-RL/uni-agent/examples/video_coder/bin/{check_script,run_blender}
echo 'CGUA installed. Next run bash envs/check.sh quick.'
