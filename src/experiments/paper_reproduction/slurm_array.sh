#!/bin/bash
# SLURM job array: line $SLURM_ARRAY_TASK_ID of a job file = one training run.
#
# From the repo root on the cluster (see repro/README.md, "Cluster setup"):
#   python repro/experiments.py slurm --where all --python ~/mamba/envs/togl/bin/python > repro/jobs.txt
#   sbatch -p GPU --gres=gpu:1 --exclude=diufrd203,diufrd205,diufrd206,diufrd207 \
#          --array=1-$(wc -l < repro/jobs.txt)%16 repro/slurm_array.sh repro/jobs.txt
# torch 1.8.1/CUDA 11.1 only runs on GPUs up to Ampere: on diufrd (UniFR) the
# RTX 6000 nodes (205-207) fail with "no kernel image" and the L40S node (203)
# with "nvrtc: invalid --gpu-architecture"; RTX 3080 (202) and V100 (204) work.
# Partition / GPU / CPUs / memory are given on the sbatch command line.
# Finished runs (results JSON exists) are skipped when the job file is
# regenerated, so resubmitting only reruns what is missing.
#SBATCH --job-name=togl
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=repro/logs/slurm_%A_%a.log

set -euo pipefail
JOBS=${1:-repro/cluster_jobs.txt}
CMD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOBS")
echo "$(hostname) ${CUDA_VISIBLE_DEVICES:-cpu} :: $CMD"
# CUDA 11.1 runtime libs (cudatoolkit=11.1 in the env) for the torch-sparse/scatter GPU wheels.
export LD_LIBRARY_PATH=$HOME/mamba/envs/togl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
# W&B live monitoring: on by default (project "togl-repro"); needs `wandb login`
# once on the cluster. Set WANDB_MODE=disabled to turn it off.
export WANDB_PROJECT=${WANDB_PROJECT:-togl-repro}
export WANDB_SILENT=true
eval "$CMD"
