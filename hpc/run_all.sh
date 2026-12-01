#!/bin/sh
#BSUB -q gpuv100
#BSUB -J runall
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 4:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/runall.out
#BSUB -e hpc/logs/runall.err

# Everything except the folding: train the four models, train the two family heads, and
# sample every set the report needs. Folding is a separate job because it is the slow
# part -- see hpc/fold_all.sh.

set -e
source hpc/env.sh

echo "########## phase 1: training"
uv run python train.py --model mlp         --epochs 30 --patience 5
uv run python train.py --model gru         --epochs 30 --patience 5
uv run python train.py --model transformer --epochs 30 --patience 5 --lr 1e-3
uv run python train.py --model crnn        --epochs 30 --patience 5

echo "########## phase 1: sampling"
for m in mlp gru transformer; do
    uv run python sample.py --checkpoint checkpoints/$m.pt --num 256
done

echo "########## phase 2: family heads"
uv run python train_classifier.py --checkpoint checkpoints/gru.pt --epochs 20
uv run python train_classifier.py --checkpoint checkpoints/transformer.pt --epochs 20
mv results/prefix_accuracy.csv results/prefix_accuracy_transformer.csv
uv run python train_classifier.py --checkpoint checkpoints/gru.pt --epochs 20

echo "########## phase 2: transformer trunk, HU only"
uv run python sample_guided.py --checkpoint checkpoints/transformer.pt \
    --classifier checkpoints/transformer_clf.pt --family HU \
    --sweep 0 1 2 3 5 10 20 50 --num 256
mv results/guidance_sweep_HU.csv results/guidance_sweep_HU_transformer.csv

echo "########## phase 2: gru trunk, both families"
for fam in HU HPr; do
    uv run python sample_guided.py --checkpoint checkpoints/gru.pt \
        --classifier checkpoints/gru_clf.pt --family $fam \
        --sweep 0 1 2 3 5 10 20 50 --num 256
done

echo "########## phase 3: classifier-free guidance"
for fam in HU HPr; do
    uv run python sample_cfg.py --checkpoint checkpoints/crnn.pt \
        --classifier checkpoints/gru_clf.pt --family $fam \
        --sweep 0 1 2 3 5 10 20 50 --num 256
done

echo "########## done"
ls results/sequences/ | wc -l
