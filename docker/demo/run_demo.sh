#!/usr/bin/env bash
# Headless demo for 360SD-Net: evaluation of released checkpoints on bundled samples.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUTPUT_DIR="${OUTPUT_DIR:-$(mktemp -d)}"
export OUTPUT_DIR
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "[demo] no nvidia-smi"

python docker/demo/eval_bundled.py --outdir "$OUTPUT_DIR"

echo "[demo] upstream testing.py on data/inference/MP3D"
python docker/demo/run_testing.py --datapath data/inference/MP3D/ \
    --checkpoint checkpoints/MP3D_checkpoint/checkpoint.tar \
    --outfile "$OUTPUT_DIR/small_inference" 2>&1 | grep -v Warning
n=$(find "$OUTPUT_DIR/small_inference" -name '*.npy' | wc -l)
echo "[demo] testing.py wrote $n disparity maps"
if [ "$n" -eq 3 ] && [ -f "$OUTPUT_DIR/PASS" ]; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
    exit 1
fi
