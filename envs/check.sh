#!/usr/bin/env bash
# Local synthetic tests. Never pass model credentials to the test processes.
set -euo pipefail
unset VC_RENDER_DEVICE CDPATH GPT_API_KEY OPENAI_API_KEY PYTHONHOME LD_LIBRARY_PATH LD_PRELOAD VC_OPENVID_ROOT
R="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
cd "$R"
v="$R/Video-Coder-RL/uni-agent/examples/video_coder"
b="$R/envs/runtime"
p="$R/envs/CGUA/bin/python"
[[ -x "$p" ]] || { echo 'First run bash envs/install.sh' >&2; exit 1; }
mode=${1:-quick}
case "$mode" in
    quick|full) ;;
    *) echo 'Usage: bash envs/check.sh [quick|full]' >&2; exit 2 ;;
esac
mkdir -p "$b"/{home,cache,tmp,processes} envs/checks our_bmk
out="$(mktemp -d "$R/envs/checks/offline-XXXXXXXX")"
echo "Check results: $out"
export HOME="$b/home" XDG_CACHE_HOME="$b/cache" TMPDIR="$b/tmp" PATH="$R/envs/CGUA/bin:/usr/bin:/bin"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1 VC_COLOR_ROOT="$R" PYTHONPATH="$v:$R/tests:$R"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MSWEA_SILENT_STARTUP=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export GPT_API_BASE=https://offline.invalid/v1 VC_MODEL=openai/offline-model MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=3
# Check interpreter isolation and the CPU/CUDA builds without requiring a GPU.
for env in "$R/envs/CGUA" "$R/envs/CGUA/components/"{vision,inference}; do
    "$p" -IB -m pip --python "$env/bin/python" check
done
"$R/envs/CGUA/components/vision/bin/python" -IB - <<'PYVISION'
import sys, torch, cv2, sam2, utils3d_moge
from pathlib import Path
assert Path(sys.prefix) == Path.cwd() / "envs/CGUA/components/vision"
assert torch.__version__ == "2.7.1+cpu"
sys.path.insert(0, str(Path.cwd() / "envs/runtime/vision/src/MoGe"))
from moge.model.v2 import MoGeModel
PYVISION
"$R/envs/CGUA/components/inference/bin/python" -IB - <<'PYINFERENCE'
import sys, torch, transformers, vllm
from pathlib import Path
assert Path(sys.prefix) == Path.cwd() / "envs/CGUA/components/inference"
assert (torch.__version__, transformers.__version__, vllm.__version__) == ("2.10.0+cu128", "5.8.1", "0.19.1")
PYINFERENCE
bash run_our_bmk.sh --help >/dev/null
"$p" -B -m unittest test_prompt_enhance test_turn_budget test_scene_tools test_context_policy test_reference_layout test_turn_log test_qwen_local
opts=()
if [[ "$mode" == quick ]]; then opts+=(--quick); fi
envs/bpy-python "$R/envs/test_cycles.py" "$out" "${opts[@]}"
envs/bpy-python "$R/tests/test_scene_tools_render.py"
if [[ "$mode" == full ]]; then
    "$p" -B tests/test_color_contract.py "$out/contract"
    (cd "$v" && "$p" -B "$R/tests/test_color_render.py" test "$out/scenes")
fi
echo 'CHECKS PASSED'
