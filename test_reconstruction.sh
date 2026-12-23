#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
mkdir -p -m 700 "$root/our_bmk"
exec bash "$root/run_our_bmk.sh" --reconstruction-only --run-id "recon_$(date +%Y%m%d_%H%M%S)_$$" "$@"
