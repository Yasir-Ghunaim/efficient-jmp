#!/bin/bash --login
#SBATCH -N 1
#SBATCH --job-name QM9
#SBATCH -o output/gpu.%A.out
#SBATCH -e output/gpu.%A.err
#SBATCH --mail-type=FAIL
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:v100:2
#SBATCH --mem=192G
#SBATCH --cpus-per-task=12

#####
hostname
nvidia-smi
conda activate efficient_jmp
#####

cd ..
python finetune.py \
    --dataset_name "qm9" \
    --target "U_0" \
    --lr 8.0e-5 \
    --epochs 100 \
    --num_blocks 5 \
    --enable_wandb \

    
