#!/bin/bash --login
#SBATCH -N 1
#SBATCH --job-name SPICE
#SBATCH -o output/gpu.%A.out
#SBATCH -e output/gpu.%A.err
#SBATCH --mail-type=FAIL
#SBATCH --time=22:00:00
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
    --dataset_name "spice" \
    --target "solvated_amino_acids" \
    --lr 1.0e-4 \
    --num_blocks 5 \
    --epochs 160 \
    --model_name "equiformer_v2" \
    --distillation \
    --enable_wandb \


    
