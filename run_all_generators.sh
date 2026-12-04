#!/usr/bin/env bash

set -e

DATA="../../../ENHANCE_SAMPLING/TRPCAGE/10_DATA_TRPCAGE.npy"

for d in collective_jump multiscale_jump lowrank_jump displacement_jump hybrid_jump_diffusion; do

    echo ""
    echo "============================================================"
    echo "Starting: $d"
    echo "Log: $d/training.log"
    echo "============================================================"

    cd "$d"

    python -u train.py \
        --data "$DATA" \
        --epochs 10000 \
        --batch-size 4096 \
        > training.log 2>&1

    cd ..

    echo "Finished: $d"

done
