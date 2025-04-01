#!/bin/bash --login
#SBATCH -N 1
#SBATCH --job-name MD17
#SBATCH -o output/gpu.%A.out
#SBATCH -e output/gpu.%A.err
#SBATCH --mail-type=FAIL
#SBATCH --time=24:10:00
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=6

#####
hostname
nvidia-smi
conda activate efficient_jmp
##### 

cd ..
python finetune.py \
    --dataset_name "rmd17" \
    --target "aspirin" \
    --lr 8.0e-5 \
    --num_blocks 5 \
    --epochs 600 \
    --enable_wandb \
