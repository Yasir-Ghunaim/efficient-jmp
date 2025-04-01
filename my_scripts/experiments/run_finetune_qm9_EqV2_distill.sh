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
CUDA_VISIBLE_DEVICES=0,1 python finetune.py \
    --dataset_name "qm9" \
    --target "U_0" \
    --lr 1.0e-4 \
    --epochs 100 \
    --num_blocks 5 \
    --model_name "equiformer_v2" \
    --distillation \
    --enable_wandb \

    
