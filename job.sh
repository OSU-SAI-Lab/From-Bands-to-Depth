#!/bin/bash
#SBATCH --job-name=sbu_test
#SBATCH --output=final.log
#SBATCH --partition=moortgat-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:8
#SBATCH --mem=0
#SBATCH --ntasks-per-node=12
#SBATCH --time=300:00:00
#SBATCH -w u181

# Activate conda environment
source ~/miniconda3/bin/activate
conda activate test_env

# Run the script
python CAM.py

