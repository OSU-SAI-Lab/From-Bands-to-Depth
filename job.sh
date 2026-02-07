#!/bin/bash
#SBATCH --job-name=sbu_test
#SBATCH --output=final.log
#SBATCH --partition=moortgat-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:8
#SBATCH --mem=0
#SBATCH --ntasks-per-node=12
#SBATCH --time=00:20:00
#SBATCH -w u181

# Activate conda environment, make sure to adjust the path to your conda installation and environment name
source ~/miniconda3/bin/activate
conda activate bathy_env

# Run the script
python src/CAM.py

