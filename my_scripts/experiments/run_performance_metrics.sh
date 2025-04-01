GPU_NAME="V100"

cd ..
python compute_flops_throughput.py --target_blocks 5 --gpu_name "$GPU_NAME"
python compute_flops_throughput.py --target_blocks 4 --gpu_name "$GPU_NAME"
python compute_flops_throughput.py --target_blocks 3 --gpu_name "$GPU_NAME"
python compute_flops_throughput.py --target_blocks 2 --gpu_name "$GPU_NAME"
python compute_flops_throughput.py --target_blocks 4 --small --gpu_name "$GPU_NAME"