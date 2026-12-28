#!/bin/bash
cd "$(dirname "$0")" || exit 1
[ -x runtime/python/bin/python3 ] || { echo "Run \"Install Roundtable (macOS).command\" first."; read -r -p "Press Return to close." _; exit 1; }
export PYTHONNOUSERSITE=1
runtime/python/bin/python3 run.py
read -r -p "Press Return to close." _
