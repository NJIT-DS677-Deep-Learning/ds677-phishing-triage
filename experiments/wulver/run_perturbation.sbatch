#!/bin/bash -l
#SBATCH --job-name=phish-robustness
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-6%1
#SBATCH --output=experiments/wulver/logs/perturb_%A_%a.out
#SBATCH --error=experiments/wulver/logs/perturb_%A_%a.err

# Seven original configurations, including the clean control.
# Submit only after the clean batch job succeeds.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${WULVER_ACCOUNT:?Set the actual course account and pass --account at submission}"
if [[ "${SLURM_JOB_ACCOUNT:-}" != "$WULVER_ACCOUNT" ]]; then
    echo "SLURM job account differs from the requested course account" >&2
    exit 1
fi
: "${DS677_ENV:?Set DS677_ENV to your course Conda environment path}"
module load CUDA
module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$DS677_ENV"
export HF_HOME="$PWD/.cache/huggingface"
test -f results/bert_run.json
test -f results/baseline_thresholds.json
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "GPU unavailable"'
KINDS=(none synonym synonym obfuscate obfuscate dropkw dropkw)
STRENGTHS=(0 0.5 1 0.5 1 0.5 1)
python src/perturb.py --kind "${KINDS[$SLURM_ARRAY_TASK_ID]}" \
                     --strength "${STRENGTHS[$SLURM_ARRAY_TASK_ID]}" --seed 0
