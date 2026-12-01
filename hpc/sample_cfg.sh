#!/bin/sh
#BSUB -q gpuv100
#BSUB -J samplecfg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 1:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/samplecfg.out
#BSUB -e hpc/logs/samplecfg.err

set -e
source hpc/env.sh

uv run python sample_cfg.py --checkpoint checkpoints/crnn_reg.pt \
    --classifier checkpoints/gru_clf.pt --family HPr \
    --sweep 0 1 2 3 5 10 20 50 --num 256
