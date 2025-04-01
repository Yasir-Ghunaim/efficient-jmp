"""
Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""

import copy
import argparse
from typing import Any, cast

from jmp.lightning import GradientClippingConfig

from ...models.gemnet.config import BackboneConfig
from ...models.equiformer_v2.config import EquiformerV2Config

from ...modules.dataset.concat_dataset import MTDatasetConfig
from ...modules.ema import EMAConfig
from ...tasks.config import AdamWConfig
from ...tasks.pretrain import PretrainConfig
from ...tasks.pretrain.module import (
    LinearWarmupCosineAnnealingSchedulerConfig,
    ParamSpecificOptimizerConfig
)
from ...tasks.finetune.base import (
    WarmupCosRLPConfig,
    RLPConfig,
)
from ...tasks.finetune.base import (
    PrimaryMetricConfig,
    CheckpointBestConfig,
)
from ...utils.param_specific_util import PARAMETER_PATTERNS

def modified_PARAMETER_PATTERNS(num_blocks: int):
    # Get the existing patterns from the original function
    patterns = PARAMETER_PATTERNS(num_blocks)

    # Add specific layer patterns within interaction blocks
    layer_specific_patterns = {
        **{f"dense_ca_{i}": [f"backbone.int_blocks.{i}.dense_ca.*"] for i in range(num_blocks)},
        **{f"trip_interaction_{i}": [f"backbone.int_blocks.{i}.trip_interaction.*"] for i in range(num_blocks)},
        **{f"quad_interaction_{i}": [f"backbone.int_blocks.{i}.quad_interaction.*"] for i in range(num_blocks)},
        **{f"edge_atom_interaction_{i}": [f"backbone.int_blocks.{i}.edge_atom_interaction.*"] for i in range(num_blocks)},
        **{f"atom_edge_interaction_{i}": [f"backbone.int_blocks.{i}.atom_edge_interaction.*"] for i in range(num_blocks)},
        **{f"atom_interaction_{i}": [f"backbone.int_blocks.{i}.atom_interaction.*"] for i in range(num_blocks)},
        **{f"layers_before_skip_{i}": [f"backbone.int_blocks.{i}.layers_before_skip.*"] for i in range(num_blocks)},
        **{f"layers_after_skip_{i}": [f"backbone.int_blocks.{i}.layers_after_skip.*"] for i in range(num_blocks)},
        **{f"atom_emb_layers_{i}": [f"backbone.int_blocks.{i}.atom_emb_layers.*"] for i in range(num_blocks)},
        **{f"atom_update_{i}": [f"backbone.int_blocks.{i}.atom_update.*"] for i in range(num_blocks)},
        **{f"concat_layer_{i}": [f"backbone.int_blocks.{i}.concat_layer.*"] for i in range(num_blocks)},
        **{f"residual_m_{i}": [f"backbone.int_blocks.{i}.residual_m.*"] for i in range(num_blocks)}
    }

    # Merge the specific patterns into the main patterns dictionary
    patterns.update(layer_specific_patterns)

    return patterns


def make_parameter_specific_optimizer_config(
    config: PretrainConfig,
    num_blocks: int,
    max_lr_scales: dict[str, float],
):
    base_lr = config.optimizer.lr

    parameter_specific_optimizers: list[ParamSpecificOptimizerConfig] = []
    max_lr_scales = cast(dict[str, Any], max_lr_scales)
    for name, lr_scale in max_lr_scales.items():
        assert isinstance(lr_scale, float), f"max_lr_scales[{name}] must be float"

        optimizer = copy.deepcopy(config.optimizer)
        optimizer.lr = base_lr * lr_scale

        lrs = None
        match config.lr_scheduler:
            case WarmupCosRLPConfig():
                lrs = copy.deepcopy(config.lr_scheduler)
                # We now scale down the cos annealing min LR factor
                #   so that the final LR is the same as the original config.
                lrs.min_lr_factor = lrs.min_lr_factor / lr_scale
                lrs.min_lr_factor = max(0.01, min(0.99, lrs.min_lr_factor))

            case LinearWarmupCosineAnnealingSchedulerConfig():
                lrs = copy.deepcopy(config.lr_scheduler)
                # We now scale down the cos annealing min LR factor
                #   so that the final LR is the same as the original config.
                lrs.min_lr_factor = lrs.min_lr_factor / lr_scale
                lrs.min_lr_factor = max(0.01, min(0.99, lrs.min_lr_factor))
            case _:
                raise ValueError(
                    "You must set config.lr_scheduler to LinearWarmupCosineAnnealingSchedulerConfig to use parameter specific optimizers."
                )


        assert (
            (parameter_patterns := modified_PARAMETER_PATTERNS(num_blocks).get(name)) is not None
        ), f"modified_PARAMETER_PATTERNS[{name}] is None. You must set modified_PARAMETER_PATTERNS[{name}]"
        parameter_specific_optimizers.append(
            ParamSpecificOptimizerConfig(
                parameter_patterns=parameter_patterns,
                optimizer=optimizer,
                lr_scheduler=lrs,
            )
        )

    return parameter_specific_optimizers


def commong_config(config: PretrainConfig):
    # Set the model trainer settings for maximum performance
    config.trainer.precision = "16-mixed"
    config.trainer.set_float32_matmul_precision = "medium"
    config.trainer.supports_parameter_hooks = False
    config.trainer.supports_skip_batch_exception = False

    # Set backbone config
    if "gemnet" in config.model_name:
        config.backbone = BackboneConfig.large()
    elif "equiformer_v2" in config.model_name:
        config.backbone = EquiformerV2Config.base()

    config.primary_metric = PrimaryMetricConfig(name="loss", mode="min")

def jmp_l_pt_config_(
        config: PretrainConfig, 
        base_lr: float, 
        num_blocks_reduced: int | None,
        args: argparse.Namespace 
    ):
    commong_config(config)

    if num_blocks_reduced is not None:
        if config.model_name == "gemnet":
            config.backbone.num_blocks = num_blocks_reduced
        elif config.model_name == "equiformer_v2":
            config.backbone.num_layers = num_blocks_reduced

    if args.pretrain_jmp:
        config.trainer.max_epochs = 2
    else:
        config.trainer.max_epochs = 1

    # Optimizer settings
    config.optimizer = AdamWConfig(
        lr=base_lr,
        amsgrad=False,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    config.trainer.optimizer.log_grad_norm = True
    # config.trainer.optimizer.log_grad_norm_per_param  = True
    config.trainer.optimizer.gradient_clipping = GradientClippingConfig(
        value=1.0,
        algorithm="norm",
    )
    # LR Scheduler settings
    config.lr_scheduler = WarmupCosRLPConfig(
        warmup_steps=3000,
        warmup_start_lr_factor=0.2,
        should_restart=False,
        max_steps=6000,
        min_lr_factor=0.1,
        rlp=RLPConfig(mode="min", patience=3, factor=0.8, threshold=0.01, threshold_mode="abs"),
    )

    # LR Scheduler settings
    # config.lr_scheduler = LinearWarmupCosineAnnealingSchedulerConfig(
    #     warmup_steps=2000,
    #     warmup_start_lr_factor=0.2,
    #     min_lr_factor=0.1,
    #     max_epochs=2,
    # )

    # specific_optim_settings = {
    #     f"int_blocks_{num_blocks_reduced - 1}": 0.01, 
    # }

    # if args.distillation_type == "output":
    # config.parameter_specific_optimizers = make_parameter_specific_optimizer_config(
    #     config,
    #     config.backbone.num_blocks,
    #     specific_optim_settings
    # )

    # Regularization settings
    config.edge_dropout = 0.1
    # EMA settings
    config.ema = EMAConfig(decay=0.99)

    # Set data config
    config.num_workers = args.num_workers
    config.ckpt_best = CheckpointBestConfig()

    # Set up the JMP MT dataset config and tasks
    if args.uniform:
        config.mt_dataset = MTDatasetConfig(
            sample_type="uniform",
        )
    else:
        config.mt_dataset = MTDatasetConfig(
            sample_type="temperature",
            sample_temperature=2.0,
        )


def jmp_l_pt_config_teacher_(config: PretrainConfig):
    commong_config(config)