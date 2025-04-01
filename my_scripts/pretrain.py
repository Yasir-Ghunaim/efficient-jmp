from pathlib import Path
import os
import argparse
import copy
import yaml

import torch
from jmp.configs.pretrain.jmp_l import jmp_l_pt_config_, jmp_l_pt_config_teacher_
from jmp.tasks.pretrain import PretrainConfig, PretrainModel, TeacherModel
from jmp.tasks.pretrain.module import (
    NormalizationConfig,
    PretrainDatasetConfig,
    TaskConfig,
)

from jmp.lightning import Runner, Trainer
from jmp.lightning.model.config import BaseConfig
from jmp.utils.finetune_state_dict import (
    filter_state_dict,
    retreive_state_dict_for_finetuning,
)
from util import adjust_weights_for_reduced_mlp

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Fine-tuning script for JMP-L")
    parser.add_argument("--enable_wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--lr", type=float, default=1.0e-5, help="Learning rate for the optimizer")
    parser.add_argument("--batch_size", type=int, default=12, help="Training batch size")
    parser.add_argument("--loss", type=str, default="mae", help="Loss function to use")
    parser.add_argument("--scratch_student", action="store_true", help="Train student from scratch")
    parser.add_argument("--pretrain_jmp", action="store_true", help="Pretraining a new model following the Joint Multi-domain Pre-training")

    parser.add_argument("--num_blocks_reduced", type=int, default=4, help="Number of blocks to reduce to")
    parser.add_argument("--train_out_blocks", action="store_true", help="Train output blocks")
    parser.add_argument("--train_int_blocks", action="store_true", help="Train interaction blocks")
    parser.add_argument("--train_all", action="store_true", help="Train all layers")
    parser.add_argument("--distillation_type", choices=['feature', 'output', 'None'], required=True, help="Specify the type of distillation.")
    
    parser.add_argument("--store_features", action="store_true", help="Store interaction and output features")
        
    parser.add_argument("--feature_layer", choices=['Final', 'out_blocks.6', 'out_blocks.5'], help="Specify which layer to distill the features from.")
    parser.add_argument("--feature_loss", choices=['n2n', 'e2e', 'both'], help="Specify feature loss type.")
    parser.add_argument("--train_all_blocks", action="store_true", help="Train the target reduced and previous blocks as well")
    parser.add_argument("--supervised_loss", action="store_true", help="Add a supervised loss")
    parser.add_argument("--output_loss", action="store_true", help="Add output distill loss")
    parser.add_argument("--kd_lambda", type=float, default=1.0, help="Scale factor for KD")
    parser.add_argument("--e_lambda", type=float, default=1.0, help="Scale factor for supervised energy")
    parser.add_argument("--f_lambda", type=float, default=1.0, help="Scale factor for supervised force")
    parser.add_argument("--node_lambda", type=float, default=1.0, help="Scale factor for node features")
    parser.add_argument("--edge_lambda", type=float, default=100.0, help="Scale factor for edge features")
    parser.add_argument("--extract_visualization_features", action="store_true", help="Generate features for visualizaiton")
    parser.add_argument("--uniform", action="store_true", help="Split pretraining sets uniformly")

    parser.add_argument("--model_name", type=str, default="gemnet", help="Model name")
    parser.add_argument("--debug", action="store_true", help="Limit the number of validation samples for debugging purposes")
    parser.add_argument("--num_workers", type=int, default=6, help="Number of workers")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--task", type=str, choices=["oc20", "oc22", "ani1x", "transition1x"],
                        default="oc20,oc22,ani1x,transition1x", help="Name of the pretraining task. Choose from: oc20, oc22, ani1x, transition1x.")
    
    return parser.parse_args()

def load_global_config(filename="global_config.yaml"):
    config_path = Path(__file__).resolve().parent.parent / filename
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def configure_tasks(args):
    dataset_path = Path(args.root_path) / "datasets"

    # Set val_samples based on debug flag
    num_val_samples = 400 if args.debug else 2500
    uniform_train_size = -1
    train_sample_ratios = None
    oc20_train_path = "oc20_s2ef/all/train/"

    if args.pretrain_jmp:
        oc20_train_path = "oc20_s2ef/2M/train/"
        args.uniform = True
        uniform_train_size = 2_000_000
    
    else:
        if args.uniform:
            total_training = 178654666
            uniform_train_size = int((total_training * 0.015)/4) # Limit training to 1.5% of the dataset divided over 4 tasks
        else:
            train_sample_ratios = 0.01 #0.015 # Limit training to 1% of the dataset

    # Set the tasks
    all_tasks = {
        "oc20": TaskConfig(
            name="oc20",
            train_dataset=PretrainDatasetConfig(
                src=dataset_path / oc20_train_path,
                metadata_path=dataset_path / "oc20_s2ef/2M/train_metadata.npz",
                lin_ref=dataset_path / "oc20_s2ef/2M/linref.npz",
                max_samples=uniform_train_size if args.uniform else 100000000,
                samples_ratio=train_sample_ratios,
                is_train=True,
                seed = args.seed
            ),
            val_dataset=PretrainDatasetConfig(
                src=dataset_path / "oc20_s2ef/all/val_id/",
                metadata_path=dataset_path / "oc20_s2ef/all/val_id_metadata.npz",
                lin_ref=dataset_path / "oc20_s2ef/2M/linref.npz",
                max_samples=num_val_samples,
                is_train=False,
                seed = args.seed
            ),
            energy_loss_scale=1.0,
            force_loss_scale=73.0,
            normalization={
                "y": NormalizationConfig(mean=0.0, std=24.901469505465872),
                "force": NormalizationConfig(mean=0.0, std=0.5111534595489502),
            },
        ),
        "oc22": TaskConfig(
            name="oc22",
            train_dataset=PretrainDatasetConfig(
                src=dataset_path / "oc22/s2ef-total/train/",
                metadata_path=dataset_path / "oc22/s2ef-total/train_metadata.npz",
                lin_ref=dataset_path / "oc22/s2ef-total/linref.npz",
                is_train=True,
                max_samples=uniform_train_size if args.uniform else None,
                samples_ratio=train_sample_ratios,
                seed = args.seed
            ),
            val_dataset=PretrainDatasetConfig(
                src=dataset_path / "oc22/s2ef-total/val_id/",
                metadata_path=dataset_path / "oc22/s2ef-total/val_id_metadata.npz",
                lin_ref=dataset_path / "oc22/s2ef-total/linref.npz",
                max_samples=num_val_samples,
                is_train=False,
                seed = args.seed
            ),
            energy_loss_scale=1.0,
            force_loss_scale=80.0,
            normalization={
                "y": NormalizationConfig(mean=0.0, std=25.229595396538468),
                "force": NormalizationConfig(mean=0.0, std=0.25678861141204834),
            },
        ),
        "ani1x": TaskConfig(
            name="ani1x",
            train_dataset=PretrainDatasetConfig(
                src=dataset_path / "ani1x/lmdb/train/",
                metadata_path=dataset_path / "ani1x/lmdb/train/metadata.npz",
                lin_ref=dataset_path / "ani1x/linref.npz",
                is_train=True,
                max_samples=uniform_train_size if args.uniform else None,
                samples_ratio=train_sample_ratios,
                seed = args.seed
            ),
            val_dataset=PretrainDatasetConfig(
                src=dataset_path / "ani1x/lmdb/val/",
                metadata_path=dataset_path / "ani1x/lmdb/val/metadata.npz",
                lin_ref=dataset_path / "ani1x/linref.npz",
                max_samples=num_val_samples,
                is_train=False,
                seed = args.seed
            ),
            energy_loss_scale=1.0,
            force_loss_scale=15.0,
            normalization={
                "y": NormalizationConfig(mean=0.0, std=2.8700712783472118),
                "force": NormalizationConfig(mean=0.0, std=2.131422996520996),
            },
        ),
        "transition1x": TaskConfig(
            name="transition1x",
            train_dataset=PretrainDatasetConfig(
                src=dataset_path / "transition1x/lmdb/train/",
                metadata_path=dataset_path / "transition1x/lmdb/train/metadata.npz",
                lin_ref=dataset_path / "transition1x/linref.npz",
                is_train=True,
                max_samples=uniform_train_size if args.uniform else None,
                samples_ratio=train_sample_ratios,
                seed = args.seed
            ),
            val_dataset=PretrainDatasetConfig(
                src=dataset_path / "transition1x/lmdb/val/",
                metadata_path=dataset_path / "transition1x/lmdb/val/metadata.npz",
                lin_ref=dataset_path / "transition1x/linref.npz",
                max_samples=num_val_samples,
                is_train=False,
                seed = args.seed
            ),
            energy_loss_scale=1.0,
            force_loss_scale=14.0,
            normalization={
                "y": NormalizationConfig(mean=0.0, std=1.787466168382901),
                "force": NormalizationConfig(mean=0.0, std=0.3591422140598297),
            },
        ),
    }

    dataset_names = args.task.split(",")
    tasks = [all_tasks[dataset_name] for dataset_name in dataset_names if dataset_name in all_tasks]

    return tasks

def configure_student_model(args, teacher_config):
    """Set up the model configuration based on command-line arguments."""
    config = PretrainConfig.draft()
    config.model_name = args.model_name
    jmp_l_pt_config_(config, args.lr, args.num_blocks_reduced, args)
    if args.model_name == "gemnet":
        config.backbone.teacher_num_blocks = teacher_config.backbone.num_blocks
    else:
        config.backbone.teacher_num_blocks = teacher_config.backbone.num_layers
    config.backbone.model_role = "student"

    config.batch_size = args.batch_size
    config.eval_batch_size = 20
    config.loss = args.loss
    config.tasks = configure_tasks(args)

    config = config.finalize()

    config.args = args
    config.block_reduction_exp = True

    # Additional configuration settings
    configure_wandb(config, args)
    configure_freezing_and_blocks(config, args)
    configure_validation_and_scheduler(config)
    
    return config


def configure_teacher_model(args):
    """Set up the model configuration based on command-line arguments."""
    config = PretrainConfig.draft()
    config.model_name = args.model_name
    jmp_l_pt_config_teacher_(config)
    config.name = "teacher"
    config.backbone.model_role = "teacher"

    config.tasks = configure_tasks(args)
    # config = config.finalize(strict=False)

    config.args = args
    config.block_reduction_exp = True

    # Freeze all teacher layers
    config.freeze.embedding = True
    config.freeze.backbone = True
    config.freeze.output = True
    
    return config

def configure_wandb(config, args):
    """Configure WandB settings."""
    if args.enable_wandb:
        global_config = load_global_config()
        config.project = global_config.get("wandb").get("pretrain_project")
    else:
        config.trainer.logging.wandb.enabled = False

def configure_freezing_and_blocks(config, args):
    """Configure parameter freezing and block settings."""
    if args.train_all:
        config.freeze.embedding = False
        config.freeze.backbone = False
        config.freeze.output = False
        return
    
    else:
        config.freeze.embedding = True
        config.freeze.backbone = True
        config.freeze.output = True
    num_blocks_reduced = args.num_blocks_reduced

    if args.model_name == "gemnet":
        # FinalMLP
        config.parameters_to_not_freeze.append(f"out_mlp_E.*")
        # config.parameters_to_not_freeze.append(f"out_mlp_F.*")

        # Output Blocks
        if args.train_out_blocks:
            # (out_blocks): (0-6)
            if args.train_all_blocks:
                for i in range(1, num_blocks_reduced+1): # This exlcudes embedding block and blocks after our target block
                    # config.parameters_to_not_freeze.append(f"out_blocks.{i}.*")
                    config.parameters_to_not_freeze.append(f"out_blocks.{i}.dense_rbf.linear*")
                    config.parameters_to_not_freeze.append(f"out_blocks.{i}.layers.*")
                    config.parameters_to_not_freeze.append(f"out_blocks.{i}.seq_energy2.*")
            else:
                config.parameters_to_not_freeze.append(f"out_blocks.{num_blocks_reduced}.*")
            
        # Interaction Blocks
        if args.train_int_blocks:
            # (int_blocks): (0-5)
            if args.train_all_blocks:
                for i in range(0, num_blocks_reduced): # This exlcudes blocks after our target block
                    config.parameters_to_not_freeze.append(f"int_blocks.{i}.*")
            else:
                config.parameters_to_not_freeze.append(f"int_blocks.{num_blocks_reduced - 1}.*")

def configure_validation_and_scheduler(config):
    """Set validation and scheduler parameters."""
    if config.args.pretrain_jmp:
        config.trainer.val_check_interval = 0.05  # Run validation every 5% of the epoch 
    else:
        config.trainer.val_check_interval = 0.02  # Run validation every 5% of the epoch (almost every 30 minutes)
    # config.lr_scheduler.max_epochs = None
    # config.lr_scheduler.max_steps = 800000

def build_job_name(args, config):
    """Construct a job name based on the configuration."""
    job_name = f"PT_{args.num_blocks_reduced}"#_lr_{args.lr}"

    if args.loss != "mae":
        job_name += f"_{args.loss}"
    if args.scratch_student:
        job_name += f"_scratch"
    if args.pretrain_jmp:
        job_name += f"_newPre"
    # if args.train_all:
    #     job_name += f"_TrnAll"
    # else:
    #     if args.train_out_blocks:
    #         job_name += f"_TrnOut"
    #     if args.train_int_blocks:
    #         job_name += f"_TrnInt"
    #     if args.train_all_blocks:
    #         job_name += f"_allB"

    if args.supervised_loss:
        job_name += f"_Supervised"

    if args.distillation_type == "feature":
        job_name += f"_feature_{args.feature_layer}_{args.feature_loss}"
        if args.output_loss:
            job_name += f"_wo"
    else:
        job_name += f"_output"
    
    
    if args.kd_lambda != 1.0:
        job_name += f"_kd{args.kd_lambda:.2g}"

    if args.e_lambda != 1.0:
        job_name += f"_E{args.e_lambda:.2g}"

    if args.f_lambda != 1.0:
        job_name += f"_F{args.f_lambda:.2g}"

    if args.node_lambda != 1.0:
        job_name += f"_No{args.node_lambda:.2g}"

    if args.edge_lambda != 1.0:
        job_name += f"_Ed{args.edge_lambda:.2g}"
    
    if args.batch_size:
        job_name += f"_bs{args.batch_size}"

    if args.uniform:
        job_name += "_uniform"

    if args.model_name == "equiformer_v2":
        job_name += "_EqV2"

    return job_name


def load_gemnet_weights(teacher_model, config, args):
    """Load weights into the GemNet teacher model."""
    ckpt_path = Path(args.root_path) / "checkpoints/JMP/jmp-l.pt"
    state_dict = retreive_state_dict_for_finetuning(
        ckpt_path, load_emas=config.meta.get("ema_backbone", False)
    )

    embedding_state = filter_state_dict(state_dict, "embedding.")
    backbone_state = filter_state_dict(state_dict, "backbone.")
    output_state = filter_state_dict(state_dict, "output.")

    print("Loading weights to the Teacher Model =================")
    teacher_model.load_backbone_state_dict(
        backbone=backbone_state, embedding=embedding_state, output=output_state, strict=True
    )
    return embedding_state, backbone_state, output_state

def load_equiformer_weights(teacher_model, student_model, args):
    """Load Equiformer-V2 weights into the teacher or student model."""
    if args.pretrain_jmp:
        ckpt_path = Path(args.root_path) / "checkpoints/EquiformerV2/eq2_31M_ec4_allmd.pt"
    else:
        ckpt_path = Path(args.root_path) / "checkpoints/EquiformerV2/eq2_31M_jmp_epoch_1_step_260k_oarks1e9.ckpt"

    state_dict = torch.load(ckpt_path)['state_dict']

    # Adjust key names for compatibility
    state_dict = {key.replace("module.module", "backbone"): value for key, value in state_dict.items()}
    state_dict = {
        key.replace("backbone.energy_block", "output.energy_heads.0.energy_block")
        .replace("backbone.force_block", "output.force_heads.0.force_block"): value
        for key, value in state_dict.items()
    }

    backbone_state = filter_state_dict(state_dict, "backbone.")
    if args.pretrain_jmp:
        student_model.backbone.load_state_dict(backbone_state)
    else:
        teacher_model.load_state_dict(state_dict)
    

    embedding_state = None
    output_state = filter_state_dict(state_dict, "output.")
    
    return embedding_state, backbone_state, output_state


def transfer_teacher_weights_to_student(student_model, teacher_config, config, args, embedding_state, backbone_state, output_state):
    """Transfer filtered weights from the teacher to the student model."""
    print("Loading teacher weights to the Student Model =================")

    num_blocks_student = config.backbone.num_layers if args.model_name == "equiformer_v2" else config.backbone.num_blocks
    num_blocks_teacher = teacher_config.backbone.num_layers if args.model_name == "equiformer_v2" else teacher_config.backbone.num_blocks

    if args.model_name == "gemnet":
        # Remove extra interaction and output blocks
        keys_to_remove = [
            key for key in backbone_state.keys()
            if (key.startswith('int_blocks.') and int(key.split('.')[1]) >= num_blocks_student) or
            (key.startswith('out_blocks.') and int(key.split('.')[1]) >= (num_blocks_student + 1))
        ]
        for key in keys_to_remove:
            del backbone_state[key]

        # Adjust weights for "out_mlp_E" and "out_mlp_F"
        adjust_weights_for_reduced_mlp(backbone_state, "out_mlp_E.", num_blocks_teacher, args.num_blocks_reduced)
        adjust_weights_for_reduced_mlp(backbone_state, "out_mlp_F.", num_blocks_teacher, args.num_blocks_reduced)

        student_model.load_backbone_state_dict(backbone=backbone_state, embedding=embedding_state, output=output_state, strict=True)
    
    elif args.model_name == "equiformer_v2":
        # Remove backbone blocks beyond the student's depth
        filtered_backbone_state = {}

        for key, value in backbone_state.items():
            if key.startswith("blocks"):
                try:
                    block_idx = int(key.split(".")[1])  # Extract the block index
                    if block_idx >= num_blocks_student:
                        continue  # Skip layers beyond the student's depth
                except (IndexError, ValueError) as e:
                    print(f"Error parsing block index for key: {key} - {e}")
            
            # Keep the key if it passes the filtering criteria
            filtered_backbone_state[key] = value

        student_model.backbone.load_state_dict(filtered_backbone_state)
        student_model.output.load_state_dict(output_state)


def run_training(
    config: PretrainConfig, 
    teacher_config: PretrainConfig, 
    model_cls: type[PretrainModel], 
    teacher_model_cls: type[TeacherModel], 
    args
    ):
    """Run the training process."""

    print("Creating the Teacher Model =================")
    if args.pretrain_jmp:
        teacher_model = None
    else:
        teacher_model = teacher_model_cls(teacher_config)
    print("Creating the Student Model =================")
    student_model = model_cls(config, teacher_model)

    if args.model_name == "gemnet":
        embedding_state, backbone_state, output_state = load_gemnet_weights(teacher_model, config, args)

    elif args.model_name == "equiformer_v2":
        embedding_state, backbone_state, output_state = load_equiformer_weights(teacher_model, student_model, args)


    if not (args.scratch_student or args.pretrain_jmp):
        # Load student model from the teacher
        print("Transfer teacher weights to the Student Model =================")
        transfer_teacher_weights_to_student(
            student_model, teacher_config, config, args, 
            embedding_state, backbone_state, output_state
        )

            
    trainer = Trainer(config)
    # if not args.debug:
    trainer.validate(student_model)
    trainer.fit(student_model)

def main():
    args = parse_args()
    global_config = load_global_config()
    args.root_path = global_config.get("root_path", None)

    teacher_config = configure_teacher_model(args)
    config = configure_student_model(args, teacher_config)
    config.name = build_job_name(args, config)

    print("The arguments are:", args)
    print(config)

    if "SLURM_JOB_ID" in os.environ:
        os.environ["SUBMITIT_EXECUTOR"] = "slurm"
    runner = Runner(run_training)
    runner([(config, teacher_config, PretrainModel, TeacherModel, args)])

if __name__ == "__main__":
    main()
