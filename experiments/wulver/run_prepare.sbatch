#!/bin/bash -l
#SBATCH --job-name=phish-clean
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/wulver/logs/clean_%j.out
#SBATCH --error=experiments/wulver/logs/clean_%j.err

# Submit from project root with --account and DS677_ENV set. See README.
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
mkdir -p "$HF_HOME"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "GPU unavailable"'
python -m pip freeze > results_environment.txt
python src/prepare_data.py
python src/baselines.py
python src/run_model.py
python src/compare.py
