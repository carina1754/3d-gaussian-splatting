#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
    echo "Activated venv: $(which python)"
else
    echo "ERROR: .venv not found. Run: uv venv && uv sync"
    exit 1
fi

SCENE="${SCENE:-Scene01}"
VARIATION="${VARIATION:-clone}"
CAMERA_ID="${CAMERA_ID:-0}"
VKITTI2_ROOT="${VKITTI2_ROOT:-./data/vkitti2}"
OUTPUT_DIR="${OUTPUT_DIR:-./output}"
ITERATIONS="${ITERATIONS:-7000}"
FRAME_STEP="${FRAME_STEP:-1}"

echo "============================================================"
echo "  vKITTI2 + 3D Gaussian Splatting Pipeline (minGS)"
echo "============================================================"
echo "  Scene:      $SCENE"
echo "  Variation:  $VARIATION"
echo "  Camera:     $CAMERA_ID"
echo "  Data root:  $VKITTI2_ROOT"
echo "  Output:     $OUTPUT_DIR"
echo "  Iterations: $ITERATIONS"
echo "  Frame step: $FRAME_STEP"
echo "============================================================"

python run_pipeline.py \
    --vkitti2_root "$VKITTI2_ROOT" \
    --scene "$SCENE" \
    --variation "$VARIATION" \
    --camera_id "$CAMERA_ID" \
    --output_dir "$OUTPUT_DIR" \
    --iterations "$ITERATIONS" \
    --frame_step "$FRAME_STEP" \
    "$@"
