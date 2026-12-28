#!/usr/bin/env bash
set -euo pipefail
source threads.sh
mkdir -p cache bank results
python experts.py "cache/$1.npz" .
python forecast.py "cache/$1.npz"
