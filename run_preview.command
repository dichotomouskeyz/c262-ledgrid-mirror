#!/bin/zsh
# Usage: ./run_preview.command [macbook|c270] [extra ledgrid options]
cd "$(dirname "$0")"
.venv/bin/python ledgrid.py --profile "${1:-macbook}" "${@:2}"
