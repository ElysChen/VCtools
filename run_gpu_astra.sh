#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export VC_OPENVID_ROOT="${VC_OPENVID_ROOT:-../../our_input_vc}"
export VC_MODEL="${VC_MODEL:-openai/gpt-6.3-astra}" GPT_API_BASE=https://api.openai.com/v1
id="${1:-astra_$(date +%Y%m%d_%H%M%S)}"
[[ "$id" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || exit 2
export VC_RENDER_DEVICE=GPU
if [[ -z ${GPT_API_KEY:-} ]]; then
    read -rsp 'OpenAI API key (hidden): ' GPT_API_KEY
    printf '\n'
fi
export GPT_API_KEY
bash run_our_bmk.sh --run-id "$id" 01 02 03 04 05 06 07 08
