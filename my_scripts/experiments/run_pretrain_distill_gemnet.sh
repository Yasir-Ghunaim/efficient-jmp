#!/bin/bash --login
#SBATCH -N 1
#SBATCH --job-name pretrain
#SBATCH -o output_pretrain/gpu.%A.out
#SBATCH -e output_pretrain/gpu.%A.err
#SBATCH --mail-type=FAIL
#SBATCH --time=26:00:00
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=192G
#SBATCH --cpus-per-task=12

#  
#####
hostname
nvidia-smi
conda activate efficient_jmp
##### 


cd ..
CUDA_VISIBLE_DEVICES=0,1 python pretrain.py \
    --lr 1.0e-5 \
    --batch_size 10 \
    --num_blocks_reduced 2 \
    --loss mae \
    --distillation_type "feature" \
    --feature_layer "Final" \
    --feature_loss "both" \
    --train_int_blocks \
    --train_out_blocks \
    --train_all_blocks \
    --output_loss \
    --e_lambda 1.0 \
    --f_lambda 1.0 \
    --node_lambda 10.0 \
    --edge_lambda 1.0 \
    --num_workers 6 \
    --enable_wandb \
