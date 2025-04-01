from pathlib import Path
import os
import argparse
import torch
import torch.nn as nn
import math
import yaml

from jmp.configs.finetune.jmp_l import jmp_l_ft_config_
from jmp.configs.finetune.rmd17 import jmp_l_rmd17_config_
from jmp.configs.finetune.qm9 import jmp_l_qm9_config_
from jmp.configs.finetune.md22 import jmp_l_md22_config_
from jmp.configs.finetune.spice import jmp_l_spice_config_
from jmp.configs.finetune.matbench import jmp_l_matbench_config_
from jmp.configs.finetune.qmof import jmp_l_qmof_config_

from jmp.tasks.finetune.base import FinetuneConfigBase, FinetuneModelBase
from jmp.tasks.finetune.rmd17 import RMD17Config, RMD17Model
from jmp.tasks.finetune.qm9 import QM9Config, QM9Model
from jmp.tasks.finetune.md22 import MD22Config, MD22Model
from jmp.tasks.finetune.spice import SPICEConfig, SPICEModel
from jmp.tasks.finetune.matbench import MatbenchConfig, MatbenchModel
from jmp.tasks.finetune.qmof import QMOFConfig, QMOFModel

from jmp.lightning import Runner, Trainer
from jmp.lightning.model.config import BaseConfig
from jmp.utils.finetune_state_dict import (
    filter_state_dict,
    retreive_state_dict_for_finetuning,
)

def load_global_config(filename="global_config.yaml"):
    config_path = Path(__file__).resolve().parent.parent / filename
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

# Set up argument parser
parser = argparse.ArgumentParser(description="Fine-tuning script for JMP-L")
parser.add_argument("--dataset_name", type=str, required=True, help="Name of the dataset")
parser.add_argument("--target", type=str, required=True, help="Target molecule for the dataset")
parser.add_argument("--fold", type=int, default=0, help="Fold for Matbench dataset")
parser.add_argument("--enable_wandb", action="store_true", help="Enable wandb logging")
parser.add_argument("--enable_lora", action="store_true", help="Enable LoRA")
parser.add_argument("--lora_rank", type=int, default=16, help="Rank for LoRA")
parser.add_argument("--lora_alpha", type=int, default=1, help="Alpha for LoRA")
parser.add_argument("--num_blocks", type=int, default=6, help="Number of interaction blocks")
parser.add_argument("--lr", type=float, default=8.0e-5, help="Learning rate for the optimizer")
parser.add_argument("--scratch", action="store_true", help="Train from scratch")
parser.add_argument("--random_weights", action="store_true", help="Use random weight for the FinalMLP")
parser.add_argument("--distillation", action="store_true", help="Load the distilled state dictionary")
parser.add_argument("--ckpt_suffix", type=str, default=None, help="Suffix for checkpoint name")
parser.add_argument("--rlp_patience", type=int, default=3, help="Patience for the RLP scheduler")
parser.add_argument("--rlp_factor", type=float, default=0.8, help="Factor by which the learning rate is reduced in RLP")
parser.add_argument("--epochs", type=int, default=500, help="Number of training epochs")

# parser.add_argument("--checkpoint_path", type=str, help="Path of finetune checkpoint to load")
parser.add_argument("--small", action="store_true", help="Load the small pre-trained checkpoint")
parser.add_argument("--medium", action="store_true", help="Load the medium pre-trained checkpoint")
parser.add_argument("--large", action="store_true", help="Load the large pre-trained checkpoint")
parser.add_argument("--oc20_small_checkpoint", action="store_true", help="Load offical OC20 checkpoint")
parser.add_argument("--amp", action="store_true", help="Enable mixed precision")
parser.add_argument("--model_name", type=str, default="gemnet", help="Model name")

args = parser.parse_args()
args.distillation_type = None
args.extract_visualization_features = None
print("The arguments are:", args)

global_config = load_global_config()
args.root_path = global_config.get("root_path", None)

if args.model_name == "gemnet":
    ckpt_path = Path(args.root_path) / "checkpoints/JMP/jmp-l.pt"
    if args.small:
        ckpt_path = Path(args.root_path) / "checkpoints/JMP/jmp-s.pt"
elif args.model_name == "equiformer_v2":
    if args.medium:
        checkpoint_name = "eq2_83M_2M.pt"
    elif args.large:
        checkpoint_name = "eq2_153M_ec4_allmd.pt"
    else:
        if args.oc20_small_checkpoint:
            checkpoint_name = "eq2_31M_ec4_allmd.pt"
        else:
            checkpoint_name = "eq2_31M_jmp_epoch_1_step_260k_oarks1e9.ckpt"        
        
    ckpt_path = Path(args.root_path) / f"checkpoints/EquiformerV2/{checkpoint_name}"


def get_configs(dataset_name: str, target: str):
    dataset_name = dataset_name.lower()
    base_path = Path(args.root_path) / f"datasets/{dataset_name}/"
    
    if dataset_name == "rmd17":
        config = RMD17Config.draft()
        jmp_l_ft_config_(config, ckpt_path, lr_base=args.lr, args=args)  # Load the base JMP-L fine-tuning config
        jmp_l_rmd17_config_(config, target, base_path, args=args)  # Load the dataset-specific configuration
        config = config.finalize()  # Construct the config object
        init_model = RMD17Model

    elif dataset_name == "qm9":
        config = QM9Config.draft()
        jmp_l_ft_config_(config, ckpt_path, lr_base=args.lr, args=args)  
        jmp_l_qm9_config_(config, target, base_path) 
        config = config.finalize() 
        init_model = QM9Model

    elif dataset_name == "md22":
        config = MD22Config.draft()
        jmp_l_ft_config_(config, ckpt_path, lr_base=args.lr, args=args)  
        jmp_l_md22_config_(config, target, base_path) 
        config = config.finalize() 
        init_model = MD22Model

    elif dataset_name == "spice":
        config = SPICEConfig.draft()
        jmp_l_ft_config_(config, ckpt_path, lr_base=args.lr, args=args)  
        jmp_l_spice_config_(config, target, base_path) 
        config = config.finalize() 
        init_model = SPICEModel

    elif dataset_name == "matbench":
        config = MatbenchConfig.draft()
        jmp_l_ft_config_(config, ckpt_path, lr_base=args.lr, args=args)  
        jmp_l_matbench_config_(config, target, args.fold, base_path) 
        config = config.finalize() 
        init_model = MatbenchModel

    elif dataset_name == "qmof":
        config = QMOFConfig.draft()
        jmp_l_ft_config_(config, ckpt_path, lr_base=args.lr, args=args)  
        jmp_l_qmof_config_(config, base_path, target=target)
        config = config.finalize() 
        init_model = QMOFModel
    
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    config.block_reduction_exp = True
    print(config)
    return config, init_model


def resize_FinalMLP_state_dict(state_dict, num_blocks, head_type="E", random_weights=False):
    """
    Resize the state dictionary of the FinalMLP to match the reduced number of blocks.

    Parameters:
    - state_dict (dict): The state dictionary containing model weights.
    - num_blocks (int): The reduced number of blocks.
    - head_type (str): F for forces and E for energy 
    - random_weights (bool): Whether to initialize weights randomly or load without distillation.
    """
    final_mlp_first_layer = f'backbone.out_mlp_{head_type}.out_mlp.0.linear.weight'
    out_dim, in_dim = state_dict[final_mlp_first_layer].shape
    new_in_dim = out_dim * (num_blocks + 1)
    
    if random_weights:
        print("Initializing weights randomly for ", final_mlp_first_layer)
        new_weights = torch.empty(out_dim, new_in_dim)
        nn.init.kaiming_uniform_(new_weights, a=math.sqrt(5))
        state_dict[final_mlp_first_layer] = new_weights
    else:
        print("Loading weights without distillation")
        state_dict[final_mlp_first_layer] = state_dict[final_mlp_first_layer][:, :new_in_dim]


def device_warmup(device: str):
    warm_up = torch.randn((4096, 4096)).to(device)
    for i in range(100):
        torch.mm(warm_up, warm_up)


def reduce_gemnet_state_dict(state_dict, args, config):
    """Resize and filter the state dictionary for GemNet."""
    resize_FinalMLP_state_dict(state_dict, args.num_blocks, random_weights=args.random_weights)
    
    if config.backbone.direct_forces:
        resize_FinalMLP_state_dict(state_dict, args.num_blocks, head_type="F", random_weights=args.random_weights)
    
    max_num_blocks = 4 if args.small else 6
    removed_blocks = list(range(args.num_blocks, max_num_blocks))
    
    return {
        key: value for key, value in state_dict.items()
        if not (
            any(f"backbone.int_blocks.{idx}" in key for idx in removed_blocks) or
            any(f"backbone.out_blocks.{(idx+1)}" in key for idx in removed_blocks)
        )
    }


def reduce_equiformer_state_dict(state_dict, args):
    """Filter out backbone blocks beyond the student's depth for Equiformer v2 while keeping other components."""
    filtered_state = {}    
    for key, value in state_dict.items():
        if key.startswith("backbone.blocks"):
            try:
                block_idx = int(key.split(".")[2])  # Extract the block index
                if block_idx >= args.num_blocks:
                    continue  # Skip layers beyond the student's depth
            except (IndexError, ValueError) as e:
                print(f"Error parsing block index for key: {key} - {e}")
        
        filtered_state[key] = value
    
    return filtered_state


def expand_embedding_state_dict(state_dict, new_embedding_shape):
    """Expand the embeddings in the state dictionary to match the new number of elements for specific keys."""
    keys_to_expand = [
        "backbone.sphere_embedding.weight",
        "backbone.edge_degree_embedding.source_embedding.weight",
        "backbone.edge_degree_embedding.target_embedding.weight",
    ]

    num_new_elements, embedding_dim = new_embedding_shape
    
    for i in range(8):  # Adjust based on the max number of blocks
        keys_to_expand.extend([
            f"backbone.blocks.{i}.ga.source_embedding.weight",
            f"backbone.blocks.{i}.ga.target_embedding.weight",
        ])

    for key in keys_to_expand:
        if key in state_dict and state_dict[key].shape[0] != num_new_elements:
            old_weights = state_dict[key]
            new_weights = torch.randn((num_new_elements, embedding_dim), device=old_weights.device).uniform_(-1, 1)
            new_weights[:old_weights.shape[0], :] = old_weights  # Copy old weights
            state_dict[key] = new_weights
    
    return state_dict

def run(config: FinetuneConfigBase, model_cls: type[FinetuneModelBase]) -> None:
    if (ckpt_path := config.meta.get("ckpt_path")) is None:
        raise ValueError("No checkpoint path provided")
    
    model = model_cls(config)

    # Load the checkpoint
    if not args.scratch:
        print("Loading backbone =================")
        if args.model_name == "gemnet":
            state_dict = retreive_state_dict_for_finetuning(
                ckpt_path, load_emas=config.meta.get("ema_backbone", False)
            )
        elif args.model_name == "equiformer_v2":
            state_dict = torch.load(ckpt_path)['state_dict']
            # Adjust key names for compatibility
            state_dict = {key.replace("module.module", "backbone"): value for key, value in state_dict.items()}
            state_dict = {
                key.replace("backbone.energy_block", "output.energy_heads.0.energy_block")
                .replace("backbone.force_block", "output.force_heads.0.force_block"): value
                for key, value in state_dict.items()
            }
            if args.dataset_name == "qmof":
                new_embedding_shape = model.backbone.sphere_embedding.weight.shape
                state_dict = expand_embedding_state_dict(state_dict, new_embedding_shape)

        # if args.checkpoint_path:
        #     ckpt_path_reduced = Path(args.root_path + args.checkpoint_path)
        #     state_dict = torch.load(ckpt_path_reduced, map_location="cpu")["state_dict"]
        #     model.load_state_dict(state_dict, strict=False)

        # else:
        is_gemnet_full_pruned = args.model_name == "gemnet" and ((not args.small and args.num_blocks < 6) or (args.small and args.num_blocks < 4))
        is_equiformer_v2_full_pruned = args.model_name == "equiformer_v2" and (
            (args.large and args.num_blocks < 20) or
            (args.medium and args.num_blocks < 12) or
            (not args.medium and not args.large and args.num_blocks < 8)
        )
        if is_gemnet_full_pruned or is_equiformer_v2_full_pruned:
            # Distillation checkpoint
            if args.distillation:
                print(f"Loading checkpoint for {args.num_blocks} interaction blocks")                
                suffix = ""
                if args.ckpt_suffix:
                    suffix = f"-{args.ckpt_suffix}"

                if args.model_name == "gemnet":
                    ckpt_path_reduced = Path(args.root_path) / f"checkpoints/JMP/jmp-l-{args.num_blocks}B{suffix}.ckpt"
                elif args.model_name == "equiformer_v2":
                    ckpt_path_reduced = Path(args.root_path) / f"checkpoints/EquiformerV2/eq2-jmp-{args.num_blocks}B-out-feat-unsup.ckpt"

                print("Loading checkpoint from path:", ckpt_path_reduced)
                state_dict = torch.load(ckpt_path_reduced, map_location="cpu")["state_dict"]

                if args.model_name == "equiformer_v2" and args.dataset_name == "qmof":
                    new_embedding_shape = model.backbone.sphere_embedding.weight.shape
                    state_dict = expand_embedding_state_dict(state_dict, new_embedding_shape)
            
            # Block Reduction using the full checkpoint
            # (Block reduction or random_weights)
            else:
                if args.model_name == "gemnet":
                    state_dict = reduce_gemnet_state_dict(state_dict, args, config)
                elif args.model_name == "equiformer_v2":
                    state_dict = reduce_equiformer_state_dict(state_dict, args)

        backbone_state = filter_state_dict(state_dict, "backbone.")
        if args.model_name == "gemnet":
            embedding_state = filter_state_dict(state_dict, "embedding.atom_embedding.")
            model.load_backbone_state_dict(backbone=backbone_state, embedding=embedding_state, strict=True)
        elif args.model_name == "equiformer_v2":
            model.backbone.load_state_dict(backbone_state)

    trainer = Trainer(config)

    trainer.validate(model)
    trainer.fit(model)
    # trainer.test(model, ckpt_path=ckpt_path_reduced)
    trainer.test(model)

config, init_model = get_configs(args.dataset_name, args.target)

# Construct the job name
job_name = f"main_{args.dataset_name}_{args.target}_ep{args.epochs}"

if args.dataset_name == "matbench":
   job_name += f"_fold{args.fold}" 

if hasattr(config, 'gradient_forces') and not config.gradient_forces:
    job_name += "_direct"

if args.enable_lora:
    job_name += f"_LoRA_r_{args.lora_rank}_a_{args.lora_alpha}"

job_name += f"_LR_{args.lr}"

if args.scratch:
    job_name += f"_scratch"


if args.random_weights:
    job_name += f"_randW"
elif not args.distillation:
    job_name += f"_no_distil"


if args.amp:
    job_name += f"_amp"

if args.ckpt_suffix:
    job_name += f"_{args.ckpt_suffix}"

    

job_name += f"_B{args.num_blocks}"

if args.model_name == "equiformer_v2":
    job_name += "_EqV2"


if args.oc20_small_checkpoint:
    job_name += "_oc20Checkpoint"


# if args.num_blocks < 6:
#      job_name += f"_reduced"


config.name = job_name

if args.enable_wandb:
    # Define WandB parameters
    config.project = global_config.get("wandb").get("finetune_project")
else:
    # Disable wandb logging (for debugging)
    config.trainer.logging.wandb.enabled = False

config.args = args

if "SLURM_JOB_ID" in os.environ:
    os.environ["SUBMITIT_EXECUTOR"] = "slurm"

configs: list[tuple[FinetuneConfigBase, type[FinetuneModelBase]]] = []
configs.append((config, init_model))

# for config, _ in configs:
#     assert config.backbone.scale_file, f"Scale file not set for {config.name}"

runner = Runner(run)
# runner.fast_dev_run(configs)
# runner(configs, reset_id=False)
runner(configs)