#!/bin/bash --login
#SBATCH -N 1
#SBATCH --job-name MD17
#SBATCH -o output/gpu.%A.out
#SBATCH -e output/gpu.%A.err
#SBATCH --mail-type=FAIL
#SBATCH --time=22:00:00
#SBATCH --gres=gpu:a100:1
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
    --lr 1.0e-4 \
    --num_blocks 20 \
    --small \
    --scratch \
    --model_name "equiformer_v2" \
    --epochs 600 \
    --enable_wandb \
