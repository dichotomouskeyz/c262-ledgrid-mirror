#!/bin/zsh
cd "$(dirname "$0")"
.venv/bin/python ledgrid.py --profile "${1:-macbook}" "${@:2}"
