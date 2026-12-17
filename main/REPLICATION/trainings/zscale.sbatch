#!/bin/bash
# The Var(z) (zscale) cluster runs behind the paper's Fig. 24 (zscale_theory_fig.py). RECONSTRUCTED 2026-12-17, not
# verbatim: the original ~/cgw_zscale/zscale.sbatch on the ELSC cluster was written in the Var(z) worktree (local branch
# zscale-exp on a desktop that is no longer available) and was never committed. Rebuilt from that session's transcript:
# its own description of the file, its #SBATCH lines as printed 2026-11-15, and the export lines of its template.
# Task numbers are this repository's (train_bayes_generator.py's TASKS; the worktree's were 32 lower for 123-306, and its
# 307-338 are 339-370 here). The array lists the 131 runs that ran; the others of 155-370 were cancelled or never run.
# Each run: --label joint, 8,000 episodes, batch 10k; seeds and numbers need not match the originals exactly.
#SBATCH --job-name=cgw-zscale
#SBATCH --partition=elscn.q
#SBATCH --account=kadmon-lab
#SBATCH --cpus-per-task=12
#SBATCH --mem=10G
#SBATCH --exclude=elscn-[23-27,29-35,37,39-40,54,56-57,192-193]
#SBATCH --time=14:00:00
#SBATCH --array=155-203,225-242,267,274-279,282,285-294,325-370%26
#SBATCH --output=logs/%x-%A_%a.out
cd "$HOME/cgw"
source "$HOME/miniforge3/bin/activate" cgw
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
python main/REPLICATION/trainings/train_bayes_generator.py --task "$SLURM_ARRAY_TASK_ID"
