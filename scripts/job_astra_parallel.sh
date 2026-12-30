#!/bin/bash
# One Pod, one Batch gateway session. Keep secrets out of argv, logs and PFS.
set +x
set -euo pipefail
unset CDPATH GPT_API_KEY OPENAI_API_KEY PYTHONPATH HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy
cd "$(dirname "$(realpath -e -- "$0")")/.."
case ${1:-} in
    --relay|--send-key) exec bash scripts/job_astra.sh "$@" ;;
esac
exec envs/CGUA/bin/python -IBu scripts/astra_parallel.py "$@"
