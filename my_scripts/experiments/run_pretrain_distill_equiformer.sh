#!/bin/bash --login
#SBATCH -N 1
#SBATCH --job-name pretrain
#SBATCH -o output_pretrain/gpu.%A.out
#SBATCH -e output_pretrain/gpu.%A.err
#SBATCH --mail-type=FAIL
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=400G
#SBATCH --cpus-per-task=24

#  
#####
hostname
nvidia-smi
conda activate efficient_jmp
##### 


cd ..
CUDA_VISIBLE_DEVICES=0,1,2,3 python pretrain.py \
    --lr 1.0e-5 \
    --batch_size 20 \
    --num_blocks_reduced 4 \
    --loss mae \
    --train_all \
    --distillation_type "feature" \
    --feature_layer "Final" \
    --feature_loss "n2n" \
    --output_loss \
    --node_lambda 10.0 \
    --num_workers 6 \
    --model_name "equiformer_v2" \
    --enable_wandb \
