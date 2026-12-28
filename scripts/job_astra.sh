#!/bin/bash
# Non-interactive SS-MLP job, plus developer-side and Pod terminal commands.
set +x
set -euo pipefail
unset CDPATH GPT_API_KEY OPENAI_API_KEY HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy NO_PROXY no_proxy
cd "$(dirname "$(realpath -e -- "$0")")/.."
case ${1:-} in
    --help|-h)
        cat <<'HELP'
Job:      bash scripts/job_astra.sh [--check] [--allow-relay] RUN_ID 01 [02 ...]
Dev host: bash scripts/job_astra.sh --relay RUN_ID PRIVATE_IPV4
Pod TTY:  bash scripts/job_astra.sh --send-key RUN_ID
HELP
        exit 0 ;;
    --relay|--send-key) exec envs/CGUA/bin/python -IBu scripts/astra_gateway.py "$@" ;;
esac
check=0
if [[ ${1:-} == --check ]]; then check=1; shift; fi
relay=()
if [[ ${1:-} == --allow-relay ]]; then relay=(--allow-relay); shift; fi
if [[ $# == 2 && $2 == --all ]]; then set -- "$1" 01 02 03 04 05 06 07 08; fi
bash run_gpu_astra.sh --check "$@"
if (( check )); then exit 0; fi
exec envs/CGUA/bin/python -IBu scripts/astra_gateway.py "${relay[@]}" "$@"
