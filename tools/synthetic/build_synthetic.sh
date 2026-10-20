#!/usr/bin/env bash
# Builds a tiny synthetic stand-in for CMR-MULTI / EMIDEC / MyoPS (same folder layout and label codes) for smoke tests.
# It contains no real patient data. Usage: bash tools/synthetic/build_synthetic.sh <work_dir>
set -euo pipefail
W="${1:-./_synthetic}"; H="$(cd "$(dirname "$0")" && pwd)"
rm -rf "$W"; mkdir -p "$W"
python "$H/make_synth.py" "$W/raw"                         # also writes $W/kaggle_input
python "$H/official_layout.py" "$W/kaggle_input" "$W/official"
python "$H/thin_variant.py" "$W/official" "$W/thin"
python "$H/emidec_tight.py" "$W/thin" "$W/input"
echo "synthetic input tree: $W/input"
