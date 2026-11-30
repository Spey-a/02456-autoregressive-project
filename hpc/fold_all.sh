#!/bin/sh
#BSUB -q gpuv100
#BSUB -J foldall
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 8:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/foldall.out
#BSUB -e hpc/logs/foldall.err

# Fold every sample set that has not been scored yet.
#
#     bsub < hpc/fold_all.sh
#
# eval.sh folds one named set, which means one job -- and one eight-gigabyte load of the
# ESMFold weights -- per set. With forty-odd sweeps that is most of the wall time spent
# loading the same model. This walks results/sequences/ instead, skips anything that
# already has a summary.csv, and folds the rest in one job.
#
# It is therefore safe to resubmit: finished sets are skipped, so a job that hits its
# walltime is resumed simply by submitting again. Run it after every sampling sweep.

source hpc/env.sh

for csv in results/sequences/*.csv; do
    stem=$(basename "$csv" .csv)
    if [ -f "results/eval/$stem/summary.csv" ]; then
        echo "=== $stem: already scored, skipping"
        continue
    fi
    echo "=== $stem"
    uv run --group eval python eval/eval.py --samples "$csv" --fold
done

echo "=== done"
