"""
Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""
import argparse
from pathlib import Path

from jmp.lightning import GradientClippingConfig

from ...models.gemnet.config import BackboneConfig
from ...models.equiformer_v2.config import EquiformerV2Config
from ...tasks.config import AdamWConfig
from ...modules.ema import EMAConfig
from ...tasks.finetune import FinetuneConfigBase
from ...tasks.finetune.base import (
    CheckpointBestConfig,
    EarlyStoppingConfig,
    RLPConfig,
    WarmupCosRLPConfig,
)
from ...utils.param_specific_util import make_parameter_specific_optimizer_config


BASE_PATH = Path(__file__).resolve().parent.parent.parent
SMALL_SCALE_FILE_PATH = BASE_PATH / "models/gemnet/scale_files/small.pt"
LARGE_SCALE_FILE_PATH = BASE_PATH / "models/gemnet/scale_files/large.pt"

def jmp_l_ft_config_(
    config: FinetuneConfigBase,
    ckpt_path: Path,
    lr_base: float = 8.0e-5,
    ema_backbone: bool = True,
    disable_force_output_heads: bool = True,
    args: argparse.Namespace = None,
):
    config.model_name = args.model_name
    
    # Set the model trainer settings for maximum performance
    config.trainer.precision = "16-mixed"
    config.trainer.set_float32_matmul_precision = "medium"
    config.trainer.supports_parameter_hooks = False
    config.trainer.supports_skip_batch_exception = False
    config.trainer.logging.wandb.log_model = False

    # Set backbone config
    if config.model_name ==  "gemnet":
        config.backbone = BackboneConfig.small() if args.small else BackboneConfig.large()
        config.backbone.num_blocks = args.num_blocks
        config.embedding.embedding_size = config.backbone.emb_size_atom
        config.backbone.scale_basis = False
    elif config.model_name == "equiformer_v2":
        if args.medium:
            config.backbone = EquiformerV2Config.medium()
        elif args.large:
            config.backbone = EquiformerV2Config.large()
        else:
            config.backbone = EquiformerV2Config.base()
        config.backbone.num_layers = args.num_blocks

        if args.dataset_name == "qmof": 
            config.backbone.max_num_elements = 95

    # Optimizer settings
    config.optimizer = AdamWConfig(
        lr=lr_base,
        amsgrad=False,
        betas=(0.9, 0.95),
        eps=1.0e-8,
        weight_decay=0.1,
    )
    config.trainer.optimizer.gradient_clipping = GradientClippingConfig(
        value=1.0,
        algorithm="value",
    )
    config.trainer.optimizer.log_grad_norm = True
    config.trainer.optimizer.log_grad_norm_per_param = False
    config.trainer.optimizer.log_param_norm = False
    config.trainer.optimizer.log_param_norm_per_param = False

    if config.model_name ==  "gemnet":
        # LR Scheduler settings
        config.lr_scheduler = WarmupCosRLPConfig(
            warmup_epochs=5,
            warmup_start_lr_factor=1.0e-1,
            should_restart=False,
            max_epochs=32,
            min_lr_factor=0.1,
            rlp=RLPConfig(mode="min", patience=args.rlp_patience, factor=args.rlp_factor),
        )

        # LLRD Settings
        if args.small:
            max_lr_scales = {
                "embedding": 0.3,
                "blocks_0": 0.35,
                "blocks_1": 0.40,
                "blocks_2": 0.55,
                "blocks_3": 0.625,
            }
        else:
            max_lr_scales = {
                "embedding": 0.3,
                "blocks_0": 0.55,
                "blocks_1": 0.40,
                "blocks_2": 0.30,
                "blocks_3": 0.40,
                "blocks_4": 0.55,
                "blocks_5": 0.625,
            }

        num_blocks = config.backbone.num_blocks
        max_lr_scales = {
            k: v for k, v in max_lr_scales.items()
            if not k.startswith("blocks_") or f"blocks_{int(k.split('_')[1])}" in [f"blocks_{i}" for i in range(num_blocks)]
        }

        config.parameter_specific_optimizers = make_parameter_specific_optimizer_config(
            config,
            num_blocks,
            max_lr_scales,
        )
    elif config.model_name == "equiformer_v2":
        config.lr_scheduler = RLPConfig(
            mode="min",
            patience=args.rlp_patience,
            factor=args.rlp_factor,
        )


    # Checkpoint loading settings
    # We want to use EMA weights from pretraining
    config.meta["ckpt_path"] = ckpt_path
    # if args.small:
    #     config.backbone.scale_file = str(SMALL_SCALE_FILE_PATH)
    # else:
    #     config.backbone.scale_file = str(LARGE_SCALE_FILE_PATH)
    config.meta["ema_backbone"] = ema_backbone

    config.ema = EMAConfig(decay=0.99)
    # Set data config
    config.num_workers = 6

    # Base early stopping settings
    config.trainer.max_epochs = args.epochs
    if args.dataset_name.lower() == "qm9":
        config.trainer.max_time = "00:47:30:00" #"07:00:00:00"
    else:
        config.trainer.max_time = "00:23:30:00" #"07:00:00:00"
    config.early_stopping = EarlyStoppingConfig(
        patience=50,
        min_delta=1.0e-8,
        min_lr=1.0e-8,
    )
    config.ckpt_best = CheckpointBestConfig()

    # If we are not using force output heads, we need to disable them
    if disable_force_output_heads:
        config.backbone.regress_forces = False
        config.backbone.direct_forces = False
