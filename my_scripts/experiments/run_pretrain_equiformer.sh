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
CUDA_VISIBLE_DEVICES=0,1,2,3 python pretrain.py \
    --lr 5.0e-4 \
    --batch_size 10 \
    --loss mae \
    --train_all \
    --distillation_type "None" \
    --supervised_loss \
    --pretrain_jmp \
    --num_workers 6 \
    --model_name "equiformer_v2" \
