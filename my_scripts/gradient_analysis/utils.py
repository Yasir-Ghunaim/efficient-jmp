from pathlib import Path
import argparse
import os 
import yaml

from jmp.tasks.pretrain import PretrainConfig
from jmp.tasks.pretrain.module import (
    NormalizationConfig,
    PretrainDatasetConfig,
    TaskConfig,
)
from jmp.configs.pretrain.jmp_l import jmp_l_pt_config_

from torch.utils.data import DataLoader, Dataset, DistributedSampler
from jmp.lightning.data.balanced_batch_sampler import BalancedBatchSampler
from torch_geometric.data.data import BaseData
from torch_geometric.data import Batch

from jmp.tasks.pretrain import PretrainModel

def load_global_config(filename="global_config.yaml"):
    config_path = Path(__file__).resolve().parent.parent.parent / filename
    with open(config_path, "r") as file:
        return yaml.safe_load(file)
    
def configure_tasks(root_path):
    dataset_path = root_path / "datasets"
    max_samples = 50

    # Set the tasks
    tasks = [
        TaskConfig(
            name="oc20",
            train_dataset=PretrainDatasetConfig(
                src=dataset_path / "oc20_s2ef/all/train/",
                metadata_path=dataset_path / "oc20_s2ef/2M/train_metadata.npz",
                lin_ref=dataset_path / "oc20_s2ef/2M/linref.npz",
                max_samples=100000000,
                seed=0
            ),
            val_dataset=PretrainDatasetConfig(
                src=dataset_path / "oc20_s2ef/all/val_id/",
                metadata_path=dataset_path / "oc20_s2ef/all/val_id_metadata.npz",
                lin_ref=dataset_path / "oc20_s2ef/2M/linref.npz",
                max_samples=max_samples,
                seed=0
            ),
            energy_loss_scale=1.0,
            force_loss_scale=73.0,
            normalization={
                "y": NormalizationConfig(mean=0.0, std=24.901469505465872),
                "force": NormalizationConfig(mean=0.0, std=0.5111534595489502),
            },
        ),
        TaskConfig(
            name="oc22",
            train_dataset=PretrainDatasetConfig(
                src=dataset_path / "oc22/s2ef-total/train/",
                metadata_path=dataset_path / "oc22/s2ef-total/train_metadata.npz",
                lin_ref=dataset_path / "oc22/s2ef-total/linref.npz",
                seed=0
            ),
            val_dataset=PretrainDatasetConfig(
                src=dataset_path / "oc22/s2ef-total/val_id/",
                metadata_path=dataset_path / "oc22/s2ef-total/val_id_metadata.npz",
                lin_ref=dataset_path / "oc22/s2ef-total/linref.npz",
                max_samples=max_samples,
                seed=0
            ),
            energy_loss_scale=1.0,
            force_loss_scale=80.0,
            normalization={
                "y": NormalizationConfig(mean=0.0, std=25.229595396538468),
                "force": NormalizationConfig(mean=0.0, std=0.25678861141204834),
            },
        ),
        TaskConfig(
            name="ani1x",
            train_dataset=PretrainDatasetConfig(
                src=dataset_path / "ani1x/lmdb/train/",
                metadata_path=dataset_path / "ani1x/lmdb/train/metadata.npz",
                lin_ref=dataset_path / "ani1x/linref.npz",
                seed=0
            ),
            val_dataset=PretrainDatasetConfig(
                src=dataset_path / "ani1x/lmdb/val/",
                metadata_path=dataset_path / "ani1x/lmdb/val/metadata.npz",
                lin_ref=dataset_path / "ani1x/linref.npz",
                max_samples=max_samples,
                seed=0
            ),
            energy_loss_scale=1.0,
            force_loss_scale=15.0,
            normalization={
                "y": NormalizationConfig(mean=0.0, std=2.8700712783472118),
                "force": NormalizationConfig(mean=0.0, std=2.131422996520996),
            },
        ),
        TaskConfig(
            name="transition1x",
            train_dataset=PretrainDatasetConfig(
                src=dataset_path / "transition1x/lmdb/train/",
                metadata_path=dataset_path / "transition1x/lmdb/train/metadata.npz",
                lin_ref=dataset_path / "transition1x/linref.npz",
                seed=0
            ),
            val_dataset=PretrainDatasetConfig(
                src=dataset_path / "transition1x/lmdb/val/",
                metadata_path=dataset_path / "transition1x/lmdb/val/metadata.npz",
                lin_ref=dataset_path / "transition1x/linref.npz",
                max_samples=max_samples,
                seed=0
            ),
            energy_loss_scale=1.0,
            force_loss_scale=14.0,
            normalization={
                "y": NormalizationConfig(mean=0.0, std=1.787466168382901),
                "force": NormalizationConfig(mean=0.0, std=0.3591422140598297),
            },
        ),
    ]

    return tasks

def configure_model(config: PretrainConfig, root_path, args):
    """Set up the model configuration based on command-line arguments."""
    
    jmp_l_pt_config_(config, base_lr=1.0e-4, num_blocks_reduced=None, args=args)
    config.name = "gradient"
    config.tasks = configure_tasks(root_path)
    return config


def get_pretrained_model_config(model_name, args):
    global_config = load_global_config()
    root_path = Path(global_config.get("root_path", None))

    if model_name == "gemnet":
        ckpt_path = root_path / "checkpoints/JMP/jmp-l.pt"
    elif model_name == "equiformer_v2":
        ckpt_path = root_path / "checkpoints/EquiformerV2/eq2_31M_jmp_epoch_1_step_260k_oarks1e9.ckpt"

    config = PretrainConfig.draft()
    config.args = args
    config.model_name = model_name
    config.trainer.logging.wandb.enabled = False
    configure_model(config, root_path, args)
    init_model = PretrainModel
    return config, init_model, ckpt_path


def collate_fn(data_list: list[BaseData]):
        return Batch.from_data_list(data_list)

def distributed_sampler(dataset: Dataset, shuffle: bool):
    return DistributedSampler(
        dataset,
        num_replicas=1,
        rank=0,
        shuffle=shuffle,
    )
    
def val_dataloader(config, dataset, device):
    sampler = distributed_sampler(dataset, shuffle=False)
    batch_sampler = BalancedBatchSampler(
        sampler,
        batch_size=config.batch_size,
        device="cpu",
    )
    data_loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    return data_loader

def train_dataloader(config, model):
    if (dataset := model.train_dataset()) is None:
        raise ValueError("No train dataset")

    sampler = distributed_sampler(dataset, shuffle=config.shuffle_val)
    if not config.use_balanced_batch_sampler:
        data_loader = DataLoader(
            dataset,
            sampler=sampler,
            batch_size=config.batch_size,
            collate_fn=collate_fn,
            num_workers=config.num_workers,
        )
    else:
        batch_sampler = BalancedBatchSampler(
            sampler,
            batch_size=config.batch_size,
            device=device,
        )
        data_loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            num_workers=config.num_workers,
        )

    return data_loader

