import torch
import argparse
import numpy as np
from deepspeed.profiling.flops_profiler import FlopsProfiler
from pathlib import Path
import pandas as pd
import os
import copy
import yaml

from jmp.configs.finetune.jmp_l import jmp_l_ft_config_
from jmp.configs.finetune.qmof import jmp_l_qmof_config_
from jmp.tasks.finetune.qmof import QMOFConfig, QMOFModel
from jmp.lightning import Trainer
from jmp.lightning.trainer.logging import default_root_dir


class PerformanceTrackingTrainer(Trainer):
    def validate(self, model):
        super().validate(model)
        # After validation, collect the results from the model
        return model.on_validation_epoch_end()

def device_warmup(device: str):
    warm_up = torch.randn((4096, 4096)).to(device)
    for i in range(100):
        torch.mm(warm_up, warm_up)

def measure_throughput(config, model_cls, device):
    model = model_cls(config)    
    trainer = PerformanceTrackingTrainer(config)
    
    # Warm-up
    device_warmup(device)
    
    # Measure throughput
    epoch_throughput, batch_throughputs = trainer.validate(model)
    batch_throughputs = batch_throughputs[3:]    
    return epoch_throughput, batch_throughputs

def measure_flops(config, model_cls, device):
    model = model_cls(config)
    trainer = Trainer(config)
    
    # Warm-up
    device_warmup(device)
    
    # Measure FLOPs
    prof = FlopsProfiler(model)
    prof.start_profile()
    trainer.validate(model)
    gflops = prof.get_total_flops() / 1e9
    num_params = prof.get_total_params()
    prof.stop_profile()
    prof.end_profile()
    
    return gflops, num_params

def calc_and_save_metrics(
        args, 
        base_metrics,
        target_metrics, 
        base_size, 
        target_size, 
        gpu_name,
        csv_file='performance_metrics.csv'
    ): 

    # Calculate throughput ratios
    tp_ratio = target_metrics['epoch_tp'] / base_metrics['epoch_tp']
    batch_tp_ratios = [
        tgt / base if tgt > 0 else float('inf')
        for base, tgt in zip(base_metrics['batch_tp'], target_metrics['batch_tp'])
    ]

    # Compute mean and standard deviation using NumPy
    mean_tp_ratio = np.mean(batch_tp_ratios)
    std_tp_ratio = np.std(batch_tp_ratios)

    if args.small:
        target_name = "JMP"
    else:
        target_name = "Our"

    # Prepare data for the CSV
    data = {
        'base': [f"JMP({round(base_size, 3)})"],
        'target': [f"{target_name}({round(target_size, 3)})"],
        'base_tp': [round(base_metrics['epoch_tp'], 3)],
        'target_tp': [round(target_metrics['epoch_tp'], 3)],
        'tp_ratio': [round(tp_ratio, 3)],
        'mean_tp_ratio': [round(mean_tp_ratio, 3)],
        'std_tp_ratio': [round(std_tp_ratio, 3)],
        'base_gflops': [round(base_metrics['gflops'], 3)],
        'target_gflops': [round(target_metrics['gflops'], 3)],
        'base_num_params': [round(base_metrics['num_params'], 3)],
        'target_num_params': [round(target_metrics['num_params'], 3)],
    }

    # Convert to a DataFrame
    df = pd.DataFrame(data)

    # Construct the full file path using os.path
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)  # Ensure the directory exists
    file_path = os.path.join(results_dir, csv_file)

    # Write to CSV, appending if the file exists
    if os.path.exists(file_path):
        df.to_csv(file_path, mode='a', header=False, index=False)
    else:
        df.to_csv(file_path, mode='w', header=True, index=False)

    print(f"Metrics appended to {csv_file}")

def load_global_config(filename="global_config.yaml"):
    config_path = Path(__file__).resolve().parent.parent / filename
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    global_config = load_global_config()
    root_path = global_config.get("root_path", None)
    ckpt_path = Path(root_path) / "checkpoints/JMP/jmp-l.pt"
    base_path = Path(root_path) / "datasets/qmof/"
    base_size = args.baseline_blocks
    target_size = args.target_blocks


    # Baseline Configuration (GemNet with 6 blocks)
    baseline_config = QMOFConfig.draft()
    baseline_args = copy.deepcopy(args)
    baseline_args.small = False
    baseline_args.num_blocks = base_size
    jmp_l_ft_config_(baseline_config, ckpt_path, args=baseline_args)  
    jmp_l_qmof_config_(baseline_config, base_path)
    baseline_config.backbone.num_blocks = base_size
    baseline_config.name = "baseline"
    baseline_config.trainer.limit_val_batches = 50
    baseline_config.trainer.logging.wandb.enabled = False
    baseline_config.trainer.default_root_dir = default_root_dir(baseline_config)
    baseline_config.args = baseline_args
    
    # Target Configuration (Smaller GemNet or (TODO) another model)
    target_config = QMOFConfig.draft()
    args.num_blocks = target_size
    jmp_l_ft_config_(target_config, ckpt_path, args=args)  
    jmp_l_qmof_config_(target_config, base_path)
    target_config.backbone.num_blocks = target_size
    target_config.name = "target"
    target_config.trainer.limit_val_batches = 50
    target_config.trainer.logging.wandb.enabled = False
    target_config.trainer.default_root_dir = default_root_dir(target_config)
    target_config.args = args

    base_metrics = {
        'epoch_tp': None,
        'batch_tp': None,
        'gflops': 0,
        'num_params': 0,

    }

    target_metrics = {
        'epoch_tp': None,
        'batch_tp': None,
        'gflops': 0,
        'num_params': 0,
    }

    # Measure FLOPs
    base_metrics['gflops'], base_metrics['num_params'] = measure_flops(baseline_config, QMOFModel, device)
    target_metrics['gflops'], target_metrics['num_params'] = measure_flops(target_config, QMOFModel, device)
    
    # Measure throughput
    base_metrics['epoch_tp'], base_metrics['batch_tp'] = measure_throughput(baseline_config, QMOFModel, device)
    target_metrics['epoch_tp'], target_metrics['batch_tp'] = measure_throughput(target_config, QMOFModel, device)

    calc_and_save_metrics(
            args, 
            base_metrics, 
            target_metrics, 
            base_size, 
            target_size,
            args.gpu_name
        )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute FLOPs and Throughput for Baseline and Target models")
    parser.add_argument("--baseline_blocks", type=int, default=6, help="Number of blocks for the baseline model")
    parser.add_argument("--target_blocks", type=int, default=3, help="Number of blocks for the target model")
    parser.add_argument("--gpu_name", type=str, default="V100", help="Name of the GPU used")
    parser.add_argument("--small", action="store_true", help="Load the small pre-trained checkpoint")
    parser.add_argument("--rlp_patience", type=int, default=3, help="Patience for the RLP scheduler")
    parser.add_argument("--rlp_factor", type=float, default=0.8, help="Factor by which the learning rate is reduced in RLP")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")

    args = parser.parse_args()
    args.model_name = "gemnet"
    args.dataset_name = "qmof"
    args.enable_lora = None
    args.distillation_type = None
    args.extract_visualization_features = None
        
    main(args)
