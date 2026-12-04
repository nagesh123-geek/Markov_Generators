
#!/usr/bin/env bash

set -e

N_SAMPLES=250000
BATCH_SIZE=4096
STEPS=200

for d in collective_jump multiscale_jump lowrank_jump displacement_jump hybrid_jump_diffusion; do

    echo ""
    echo "============================================================"
    echo "Starting sampling: $d"
    echo "============================================================"

    cd "$d"

    python -u sample.py \
        --checkpoint runs/model.pt \
        --output generated.npy \
        --n-samples $N_SAMPLES \
        --steps $STEPS \
        --batch-size $BATCH_SIZE \
        > sampling.log 2>&1

    cd ..

    echo "Finished: $d"
    echo "Outputs:"
    echo "  $d/generated.npy"
    echo "  $d/generated_trajectory.npy"
    echo "  $d/generated_time.npy"

done

echo ""
echo "All five sampling jobs completed."

