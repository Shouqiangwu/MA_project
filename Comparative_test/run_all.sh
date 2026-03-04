#!/bin/bash
# ============================================================
# One-click script: Distill (DC/DM/MTT) + Evaluate on 4 models
# Run from: code8/Comparative_test/
# Estimated total time on A100: ~5-6 hours
# ============================================================

set -e
cd "$(dirname "$0")"

echo "=========================================="
echo " Step 1/4: DC Distillation (~20 min)"
echo "=========================================="
python distill_dc.py --ipc 10 20 30 50 --iterations 1000

echo "=========================================="
echo " Step 2/4: DM Distillation (~15 min)"
echo "=========================================="
python distill_dm.py --ipc 10 20 30 50 --iterations 10000

echo "=========================================="
echo " Step 3/4: MTT (Buffer + Distillation) (~90 min)"
echo "=========================================="
python distill_mtt.py --phase all --ipc 10 20 30 50 --num_experts 100

echo "=========================================="
echo " Step 4/4: Evaluate all methods (~3.5 h)"
echo "=========================================="
python evaluate.py --methods dc dm mtt --ipcs 10 20 30 50 \
    --models resnet18 vit_tiny mobilenet_v2 convnet --steps 1000

echo "=========================================="
echo " DONE! Check results.json and console output."
echo "=========================================="
