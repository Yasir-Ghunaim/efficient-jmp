"""
Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""
import copy
import os
import math
import re
import fnmatch
from collections.abc import Iterable, Callable, Mapping
from functools import cache, partial
from logging import getLogger
from typing import Union, Annotated, Generic, Literal, TypeAlias, assert_never, cast, Any, Optional
from argparse import Namespace
import numpy as np
from datetime import datetime
import seaborn as sns

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import pack, rearrange, reduce
from lightning.pytorch.callbacks import ModelCheckpoint
from jmp.lightning import Base, BaseConfig, Field, LightningModuleBase, TypedConfig
from jmp.lightning.data.balanced_batch_sampler import BalancedBatchSampler
from jmp.lightning.util.typed import TypedModuleDict, TypedModuleList
from jmp.tasks.finetune.base import (
    PrimaryMetricConfig,
    CheckpointBestConfig,
    CheckpointLoadConfig
)
from lightning.pytorch.utilities.types import (
    LRSchedulerConfigType,
    OptimizerLRSchedulerConfig,
)
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch_geometric.data.batch import Batch
from torch_geometric.data.data import BaseData
from torch_geometric.utils import dropout_edge
from torch_scatter import scatter
from torchmetrics import SumMetric
from typing_extensions import TypeVar, override
from pydantic import root_validator, ValidationError

from ...datasets.pretrain_lmdb import PretrainDatasetConfig as PretrainDatasetConfigBase
from ...datasets.pretrain_lmdb import PretrainLmdbDataset
from ...models.gemnet.backbone import GemNetOCBackbone, GOCBackboneOutput
from ...models.gemnet.config import BackboneConfig
from ...models.equiformer_v2.equiformer_v2 import EquiformerV2Backbone, EquiformerV2EnergyHead, EquiformerV2ForceHead
from ...models.equiformer_v2.config import EquiformerV2Config

from ...models.gemnet.layers.base_layers import ScaledSiLU
from ...modules import transforms as T
from ...modules.dataset import dataset_transform as DT
from ...modules.dataset.common import CommonDatasetConfig, wrap_common_dataset
from ...modules.dataset.concat_dataset import MTDatasetConfig, MTSampledDataset
from ...modules.ema import EMAConfig
from ...modules.metrics import FMMetrics
from ...tasks.finetune.base import (
    WarmupCosRLPConfig,
    RLPConfig,
)
from ...modules.scheduler.linear_warmup_cos_rlp import (
    LinearWarmupCosineAnnealingRLPLR,
)
from ...modules.scheduler.linear_warmup_cosine_annealing import (
    LinearWarmupCosineAnnealingLR,
)
from ...modules.transforms.normalize import NormalizationConfig
from ...utils.goc_graph import (
    Cutoffs,
    Graph,
    MaxNeighbors,
    generate_graph,
    subselect_graph,
    tag_mask,
)
from ...utils.state_dict import load_state_dict
from ..config import (
    EmbeddingConfig,
    OptimizerConfig,
    OutputConfig,
    optimizer_from_config,
)

log = getLogger(__name__)


class LinearWarmupCosineAnnealingSchedulerConfig(TypedConfig):
    name: Literal["linear_warmup_cosine_annealing"] = "linear_warmup_cosine_annealing"

    warmup_steps: int = 0
    max_steps: int | None = None
    max_epochs: int | None = None
    warmup_start_lr_factor: float = 0.0
    min_lr_factor: float = 1.0e-2
    last_step: int = -1


LRSchedulerConfig: TypeAlias = Annotated[
    RLPConfig | WarmupCosRLPConfig, Field(discriminator="name")
]
# LRSchedulerConfig: TypeAlias = Annotated[
#     LinearWarmupCosineAnnealingSchedulerConfig , Field(discriminator="name")
# ]

class ParamSpecificOptimizerConfig(TypedConfig):
    name: str | None = None
    """The name of the parameter group for this config"""

    parameter_patterns: list[str] = []
    """List of parameter patterns to match for this config"""

    optimizer: OptimizerConfig | None = None
    """
    The optimizer config for this parameter group.
    If None, the default optimizer will be used.
    """

    lr_scheduler: LRSchedulerConfig | None = None
    """
    The learning rate scheduler config for this parameter group.
    If None, the default learning rate scheduler will be used.
    """


class PretrainDatasetConfig(PretrainDatasetConfigBase, CommonDatasetConfig):
    pass


class TaskConfig(TypedConfig):
    name: str
    """Name of the task."""

    train_dataset: PretrainDatasetConfig
    """Train dataset configuration."""

    val_dataset: PretrainDatasetConfig
    """Validation dataset configuration."""

    node_energy_reduction: Literal["sum", "mean"] = "sum"
    """How to reduce the node energy scalar contributions (to get the total energy)."""

    additional_units: list[str] = []
    """Additional units to log for this task."""

    energy_loss_scale: float = 1.0
    """Scale factor for the energy loss."""
    force_loss_scale: float = 1.0
    """Scale factor for the force loss."""

    normalization: dict[str, NormalizationConfig] | None = None
    """
    Normalization to apply to the target values.
    Each key is the name of the target value
    and the value is a dict with the mean and std.
    """

class FreezeConfig(TypedConfig):
    backbone: bool = False
    """Should the backbone be frozen?"""
    embedding: bool = False
    """Should the embedding layer be frozen?"""
    output: bool = False
    """Should the output layer be frozen?"""

    backbone_bases: bool = False
    """Should the basis functions in the backbone be frozen?"""
    backbone_interaction_layers: list[int] | None = None
    """Which interaction layers, if any, in the backbone should be frozen?"""
    backbone_output_layers: list[int] | None = None
    """Which output layers, if any, in the backbone should be frozen?"""

    parameter_patterns: list[str] = []
    """List of parameter patterns to freeze"""

class PretrainConfig(BaseConfig):
    optimizer: OptimizerConfig
    """Optimizer to use."""
    lr_scheduler: LRSchedulerConfig | None = None
    """Learning rate scheduler configuration. If None, no learning rate scheduler is used."""

    activation: Literal[
        "scaled_silu",
        "scaled_swish",
        "silu",
        "swish",
    ] = "scaled_silu"
    """Activation function to use."""

    loss: Literal[
        "mae",
        "mse",
        "huber"
    ] = "mae"
    """Loss function to use."""

    dropout: float | None = None
    """The dropout rate to use in GemNet."""
    edge_dropout: float | None = None
    """The percentage of edges to drop. If None, no edges are dropped."""

    embedding: EmbeddingConfig = EmbeddingConfig(
        num_elements=BackboneConfig.base().num_elements,
        embedding_size=BackboneConfig.base().emb_size_atom,
    )
    """Configuration for the embedding layer."""
    backbone: Optional[Union[BackboneConfig, EquiformerV2Config]] = None
    # backbone: Optional[BackboneConfig] = None
    """Configuration for the backbone."""
    output: OutputConfig = OutputConfig(num_mlps=5)
    """Configuration for the output head."""

    batch_size: int
    """Batch size to use."""
    eval_batch_size: int | None = None
    """Batch size to use for evaluation. If None, use the same as batch_size."""
    num_workers: int
    """Number of workers to use for data loading."""
    pin_memory: bool = True
    """Whether to use pin memory for data loading."""

    freeze: FreezeConfig = FreezeConfig()
    """Configuration for freezing parameters"""

    primary_metric: PrimaryMetricConfig
    """Primary metric to use for early stopping and checkpointing"""
    # early_stopping: EarlyStoppingConfig | None = None
    """Configuration for early stopping"""
    ckpt_best: CheckpointBestConfig | None = CheckpointBestConfig()
    """Configuration for saving the best checkpoint"""

    ckpt_load: CheckpointLoadConfig = CheckpointLoadConfig()
    """Configuration for behavior when loading checkpoints"""

    shuffle_train: bool = True
    """Should we shuffle the training dataset?"""

    shuffle_val: bool = False
    """Should we shuffle the validation dataset?"""

    model_name: str = "gemnet"
    """Name of the model"""
    
    args: Namespace = Namespace()
    """Additional arguments"""

    parameter_specific_optimizers: list[ParamSpecificOptimizerConfig] | None = None
    """Configuration for parameter-specific optimizers"""

    block_reduction_exp: bool = False
    """Flag to indicate that we are performing a block reduction experiment"""

    parameters_to_not_freeze: list[str] = []

    @property
    def activation_cls(self):
        match self.activation:
            case "scaled_silu" | "scaled_swish":
                return ScaledSiLU
            case "silu" | "swish":
                return nn.SiLU
            case None:
                return nn.Identity
            case _:
                raise NotImplementedError(
                    f"Activation {self.activation} is not implemented"
                )

    log_task_losses: bool = True
    """Log the loss for each task."""
    log_task_steps_and_epochs: bool = True
    """Log the number of steps and epochs for each task."""

    tasks: list[TaskConfig]
    """List of datasets/tasks to train on."""
    mt_dataset: MTDatasetConfig = MTDatasetConfig(
        balanced=True,
        strict=True,
    )
    """Configuration for the multi-task dataset."""

    exclude_keys: list[str] = [
        "id",  # only oc20,oc22 have this
        "fid",  # only oc20,oc22 have this
        "cell_offsets",  # only oc20 has this
        "edge_index",  # only oc20 has this
        "absolute_idx",  # only ani has this
        "target_pos",  # only ani has this
        "ref_energy",  # only ani/geom have this
        "pbc",  # only ani/transition1x have this
        "oc22",  # only oc22 has this
        "name",
    ]
    """Keys to exclude when creating a batch from a data list."""

    train_on_free_atoms_only: bool = False
    """Train only on free atoms."""

    eval_on_free_atoms_only: bool = True
    """Evaluate only on free atoms."""

    energy_loss_reduction: Literal["sum", "mean"] = "mean"
    """How to reduce the energy loss. "sum" or "mean"."""
    force_loss_reduction: Literal["sum", "mean"] = "mean"
    """How to reduce the force loss. "sum" or "mean"."""

    structurewise_loss_reduction: bool = True
    """Use the proposed structurewise loss (from the paper) reduction for the force loss."""

    ema: EMAConfig | None = None
    """Configuration for the exponential moving average."""

    # Assign backbone typing 
    @root_validator(pre=True)
    def validate_backbone(cls, values):
        backbone = values.get('backbone')
        if isinstance(backbone, dict):
            if 'attn_alpha_channels' in backbone:  # Attribute specific to EquiformerV2Config
                values['backbone'] = EquiformerV2Config(**backbone)
            elif 'num_spherical' in backbone:  # Attribute specific to BackboneConfig
                values['backbone'] = BackboneConfig(**backbone)
            else:
                raise ValidationError("Invalid backbone configuration provided.")
        return values

    @override
    def __post_init__(self):
        super().__post_init__()

        self.trainer.use_distributed_sampler = False

        if isinstance(self.backbone, BackboneConfig):
            self.backbone.dropout = self.dropout
            self.backbone.edge_dropout = self.edge_dropout


class Embedding(Base[PretrainConfig], nn.Module):
    @override
    def __init__(self, hparams: PretrainConfig):
        super().__init__(hparams)

        self.atom_embedding = nn.Embedding(
            num_embeddings=self.config.embedding.num_elements,
            embedding_dim=self.config.embedding.embedding_size,
        )

    @override
    def forward(self, data: BaseData):
        atomic_numbers = data.atomic_numbers - 1
        x = self.atom_embedding(atomic_numbers)
        return x


class Output(Base[PretrainConfig], nn.Module):
    @override
    def __init__(self, hparams: PretrainConfig):
        super().__init__(hparams)

        self.args = self.config.args

        def dims(
            emb_size: int,
            *,
            num_targets: int = self.config.backbone.num_targets,
            num_mlps: int = self.config.output.num_mlps,
        ):
            return ([emb_size] * num_mlps) + [num_targets]

        self.out_energy = TypedModuleList(
            [
                self.mlp(
                    dims(self.config.backbone.emb_size_atom),
                    activation=self.config.activation_cls,
                )
                for _ in self.config.tasks
            ]
        )
        self.out_forces = TypedModuleList(
            [
                self.mlp(
                    dims(self.config.backbone.emb_size_edge),
                    activation=self.config.activation_cls,
                )
                for _ in self.config.tasks
            ]
        )

    @override
    def forward(self, data: BaseData, backbone_out: GOCBackboneOutput):
        energy = backbone_out["energy"]
        feature_dict = backbone_out["feature_dict"]
      
        forces = backbone_out["forces"]
        V_st = backbone_out["V_st"]
        idx_t = backbone_out["idx_t"]

        batch: torch.Tensor = data.batch
        n_molecules = int(torch.max(batch).item() + 1)
        n_atoms = data.atomic_numbers.shape[0]

        energy_list: list[torch.Tensor] = []
        forces_list: list[torch.Tensor] = []

        for energy_mlp, forces_mlp, task in zip(
            self.out_energy, self.out_forces, self.config.tasks
        ):
            E_t = energy_mlp(energy)  # (n_atoms, 1)
            E_t = scatter(
                E_t,
                batch,
                dim=0,
                dim_size=n_molecules,
                reduce=task.node_energy_reduction,
            )
            energy_list.append(E_t)  # (bsz, 1)

            F_st = forces_mlp(forces)  # (n_edges, 1)
            F_st = F_st * V_st  # (n_edges, 3)
            F_t = scatter(F_st, idx_t, dim=0, dim_size=n_atoms, reduce="sum")
            forces_list.append(F_t)  # (n_atoms, 3)

        E, _ = pack(energy_list, "bsz *")
        F, _ = pack(forces_list, "n_atoms p *")

        return E, F, feature_dict


class EquiformerV2MultiOutput(nn.Module):
    def __init__(self, config, backbone):
        super().__init__()
        self.config = config
        self.tasks = config.tasks  # List of tasks

        # Create multiple heads, one for each task
        self.energy_heads = nn.ModuleList(
            [EquiformerV2EnergyHead(backbone) for _ in self.tasks]
        )
        self.force_heads = nn.ModuleList(
            [EquiformerV2ForceHead(backbone) for _ in self.tasks]
        )

    def forward(self, batch, backbone_out):
        """
        Args:
            batch: Input batch containing atomic and molecular data.
            backbone_out: Output from the EquiformerV2 backbone.
        Returns:
            energy_list: List of energy predictions for each task.
            forces_list: List of force predictions for each task.
        """
        energy_list = []
        forces_list = []
        
        feature_dict = {}
        feature_dict = backbone_out['feature_dict']
        # out_embedding = backbone_out["node_embedding"].embedding
        # node_size = out_embedding.shape[0]
        # feature_dict['node'] = out_embedding.reshape(node_size, -1)

        for energy_head, force_head, task in zip(
            self.energy_heads, self.force_heads, self.tasks
        ):
            energy = energy_head(batch, backbone_out)["energy"]
            forces = force_head(batch, backbone_out)["forces"]
            energy_list.append(energy)
            forces_list.append(forces)

        energy_tensor = torch.stack(energy_list, dim=-1)
        forces_tensor = torch.stack(forces_list, dim=-1)

        return energy_tensor, forces_tensor, feature_dict


TConfig = TypeVar(
    "TConfig", bound=PretrainConfig, default=PretrainConfig, infer_variance=True
)


class PretrainModel(LightningModuleBase[TConfig], Generic[TConfig]):
    @classmethod
    @override
    def config_cls(cls):
        return PretrainConfig

    def metric_prefix(self) -> str:
        return f"S"

    def primary_metric(self, split: Literal["train", "val", "test"] | None = "val"):
        config = self.config.primary_metric
        # metric = f"{self.metric_prefix()}/{config.name}"
        metric = f"{config.name}"
        if self.metric_prefix():
            metric = f"{self.metric_prefix()}_{config.name}"
        if split is not None:
            metric = f"{split}/{metric}"
        return metric, config.mode

    def _set_rlp_config_monitors(self):
        match self.config.lr_scheduler:
            case WarmupCosRLPConfig(rlp=RLPConfig(monitor=None) as rlp_config):
                rlp_config.monitor, rlp_config.mode = self.primary_metric()
            case _:
                pass

    @staticmethod
    def _model_validate_config(config: TConfig):
        if isinstance(config.backbone, BackboneConfig):
            assert (
                config.activation.lower() == config.backbone.activation.lower()
            ), f"{config.activation=} != {config.backbone.activation=}"

            assert (
                config.embedding.num_elements == config.backbone.num_elements
            ), f"{config.embedding.num_elements=} != {config.backbone.num_elements=}"
            assert (
                config.embedding.embedding_size == config.backbone.emb_size_atom
            ), f"{config.embedding.embedding_size=} != {config.backbone.emb_size_atom=}"

    def _construct_backbone(self):
        if self.config.model_name == "gemnet":
            backbone = GemNetOCBackbone(self.config.backbone, **dict(self.config.backbone), args = self.args)
        elif self.config.model_name == "equiformer_v2":
            backbone = EquiformerV2Backbone(**dict(self.config.backbone), args = self.args)
        return backbone

    # Copied from FinetuneConfigBase
    def load_backbone_state_dict(
        self,
        *,
        backbone: Mapping[str, Any],
        embedding: Mapping[str, Any],
        output: Mapping[str, Any] | None = None,
        strict: bool = True,
    ):
        ignored_key_patterns = self.config.ckpt_load.ignored_key_patterns

        # If we're dumping the backbone's force out heads, then we need to ignore
        #   the unexpected keys for the force out MLPs and force out heads.
        # if (
        #     not self.config.backbone.regress_forces
        #     or not self.config.backbone.direct_forces
        # ):
        #     ignored_key_patterns.append("out_mlp_F.*")
        #     for block_idx in range(self.config.backbone.num_blocks + 1):
        #         ignored_key_patterns.append(f"out_blocks.{block_idx}.scale_rbf_F.*")
        #         ignored_key_patterns.append(f"out_blocks.{block_idx}.dense_rbf_F.*")
        #         ignored_key_patterns.append(f"out_blocks.{block_idx}.seq_forces.*")

        load_state_dict(
            self.backbone,
            backbone,
            strict=strict,
            ignored_key_patterns=ignored_key_patterns,
            ignored_missing_keys=self.config.ckpt_load.ignored_missing_keys,
            ignored_unexpected_keys=self.config.ckpt_load.ignored_unexpected_keys,
        )
      
        load_state_dict(self.embedding, embedding, strict=strict, ignored_key_patterns=ignored_key_patterns)
        load_state_dict(self.output, output, strict=strict, ignored_key_patterns=ignored_key_patterns)

        log.critical("Loaded backbone state dict (backbone, embedding and output).")

    @override
    def __init__(self, hparams: TConfig, teacher_model=None):
        self._model_validate_config(hparams)
        super().__init__(hparams)
        self.args = self.config.args

        self.teacher_model = teacher_model

        # Set up callbacks
        if (ema := self.config.ema) is not None:
            self.register_callback(lambda: ema.construct_callback())

        self._set_rlp_config_monitors()

        # Set up the model
        if self.config.model_name == "gemnet":
            self.embedding = Embedding(self.config)
            self.backbone = self._construct_backbone()
            self.output = Output(self.config)
        
        elif self.config.model_name == "equiformer_v2":
            self.backbone = self._construct_backbone()
            self.output = EquiformerV2MultiOutput(self.config, self.backbone)


        # Set up the metrics
        self.train_metrics = FMMetrics(
            {
                task.name: {"idx": idx, "additional_units": task.additional_units}
                for idx, task in enumerate(self.config.tasks)
            },
            denormalize=any(task.normalization for task in self.config.tasks),
            free_atoms_only=self.config.eval_on_free_atoms_only,
        )
        self.val_metrics = FMMetrics(
            {
                task.name: {"idx": idx, "additional_units": task.additional_units}
                for idx, task in enumerate(self.config.tasks)
            },
            denormalize=any(task.normalization for task in self.config.tasks),
            free_atoms_only=self.config.eval_on_free_atoms_only,
        )

        # GemNet-OC re-uses some parameters at every layer.
        # We need to make sure that these parameters' gradients are
        # downscaled by the number of layers so that the gradients
        # are not too large.
        if self.config.model_name == "gemnet" and self.backbone.shared_parameters:
            self.register_shared_parameters(self.backbone.shared_parameters)

        self._train_dataset_sizes: list[int] | None = None
        if self.config.log_task_steps_and_epochs:
            task_steps: dict[str, SumMetric] = {}
            for task in self.config.tasks:
                metric = SumMetric()
                metric.persistent(True)
                task_steps[task.name] = metric
            self.task_steps = TypedModuleDict(task_steps)

        self.ignored_parameters = set[nn.Parameter]()
        self.parameters_to_not_freeze = self.config.parameters_to_not_freeze
        self.process_freezing()

        if (ckpt_best := self.config.ckpt_best) is not None:
            if (monitor := ckpt_best.monitor) is None:
                monitor, mode = self.primary_metric()
            else:
                if (mode := ckpt_best.mode) is None:
                    mode = "min"

            self.register_callback(lambda: ModelCheckpoint(monitor=monitor, mode=mode))
        
    
    def freeze_parameters(self, component: nn.Module, *, name: str):
        n_params = 0
        for param_name, param in component.named_parameters():
            if param in self.ignored_parameters:
                continue
            
            if any(re.match(pattern, param_name) for pattern in self.parameters_to_not_freeze):
                continue

            param.requires_grad = False
            n_params += param.numel()
        log.critical(f"Freezing {n_params} parameters in {name}")

    def named_parameters_matching_patterns(self, patterns: list[str]):
        for name, param in self.named_parameters():
            if param in self.ignored_parameters:
                continue
            if (
                matching_pattern := next(
                    (pattern for pattern in patterns if fnmatch.fnmatch(name, pattern)),
                    None,
                )
            ) is None:
                continue

            yield name, param, matching_pattern

    def process_freezing(self):
        if self.config.freeze.backbone:
            self.freeze_parameters(self.backbone, name="backbone")
        
        if self.config.freeze.output:
            self.freeze_parameters(self.output, name="output")
            
        if self.config.model_name == "gemnet":
            if self.config.freeze.embedding:
                self.freeze_parameters(self.embedding, name="embedding")

            if self.config.freeze.backbone_interaction_layers:
                for layer_idx in self.config.freeze.backbone_interaction_layers:
                    self.freeze_parameters(
                        self.backbone.int_blocks[layer_idx],
                        name=f"backbone.int_blocks[{layer_idx}]",
                    )

            if self.config.freeze.backbone_output_layers:
                for layer_idx in self.config.freeze.backbone_output_layers:
                    self.freeze_parameters(
                        self.backbone.out_blocks[layer_idx],
                        name=f"backbone.out_blocks[{layer_idx}]",
                    )

            if self.config.freeze.backbone_bases:
                self.freeze_parameters(
                    self.backbone.bases, name="backbone.bases"
                )

            if self.config.freeze.parameter_patterns:
                for (
                    name,
                    param,
                    matching_pattern,
                ) in self.named_parameters_matching_patterns(
                    self.config.freeze.parameter_patterns
                ):
                    param.requires_grad = False
                    log.info(f"Freezing {name} (pattern: {matching_pattern})")

        
        ignore_teacher_param = set[nn.Parameter]()
        if self.teacher_model:
            ignore_teacher_param.update(self.teacher_model.parameters())

        all_parameters = [
            param for param in self.parameters() if param not in ignore_teacher_param
        ]
        num_frozen = sum(
            param.numel() for param in all_parameters if not param.requires_grad
        )
        num_train = sum(
            param.numel() for param in all_parameters if param.requires_grad
        )
        num_total = sum(param.numel() for param in all_parameters)
        percent_frozen = num_frozen / num_total * 100
        log.critical(
            f"Freezing {num_frozen:,} parameters ({percent_frozen:.2f}%) out of "
            f"{num_total:,} total parameters ({num_train:,} trainable)"
        )

        # print("List of trainable Parameters:")
        # for param_name, param in self.named_parameters():
        #     if param.requires_grad:
        #         print(f"{param_name} is trainable")



    def backbone_state_dict(self):
        return {
            "backbone": self.backbone.state_dict(),
            "embedding": self.embedding.atom_embedding.state_dict(),
        }

    @override
    def on_train_batch_start(self, batch: BaseData, batch_idx: int):
        match self.config.lr_scheduler:
            case WarmupCosRLPConfig():
                self._on_train_batch_start_cos_rlp()
            case _:
                pass

        if not self.config.log_task_steps_and_epochs:
            return

        assert self._train_dataset_sizes

        task_mask = batch.task_mask  # (b, t)
        task_idx = reduce(task_mask, "b t -> t", "sum")  # (t,)
        for idx, task in enumerate(self.config.tasks):
            metric = self.task_steps[task.name]
            metric(task_idx[idx])

            step = metric.compute()
            self.log(f"train/{task.name}/step", step, sync_dist=True)

            epoch = step / self._train_dataset_sizes[idx]
            self.log(f"train/{task.name}/epoch", epoch, sync_dist=True)

    @override
    def forward(self, batch: BaseData):
        if self.config.model_name == "gemnet":
            h = self.embedding(batch)
            out: GOCBackboneOutput = self.backbone(batch, h=h)
            pred = self.output(batch, out)  # (n h), (n p h)
            
        elif self.config.model_name == "equiformer_v2":
            out = self.backbone(batch) 
            pred = self.output(batch, out)
        
        return pred

    def _task_idx_onehot(self, task_idx: int):
        return F.one_hot(
            torch.tensor([task_idx], device=self.device, dtype=torch.long),
            num_classes=len(self.config.tasks),
        ).bool()

    def _force_loss(
        self, batch: BaseData, forces: torch.Tensor, prefix
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.debug:
            assert forces.shape == batch.force.shape

        pred: torch.Tensor = rearrange(forces, "n p t -> n t p")
        target: torch.Tensor = rearrange(batch.force, "n p t -> n t p")

        mask = batch.task_mask  # b t
        mask = mask[batch.batch]  # n t
        if self.config.train_on_free_atoms_only:
            mask = mask & rearrange(~batch.fixed, "n -> n 1")

        force_loss = F.pairwise_distance(pred, target, p=2.0)  # (n, t)

        if (scale := getattr(batch, "force_scale", None)) is not None:
            # force_loss_scale: (b,)
            scale = scale[batch.batch]  # (n, t)
            if self.config.train_on_free_atoms_only:
                scale = scale[~batch.fixed]
            force_loss = force_loss * scale

        if (scale := getattr(batch, "force_scale_node", None)) is not None:
            # force_scale_node: (n, t)
            if self.config.train_on_free_atoms_only:
                scale = scale[~batch.fixed]
            force_loss = force_loss * scale

        force_loss = force_loss.masked_fill(~mask, 0.0)

        if self.config.log_task_losses:
            with torch.no_grad():
                for task_idx, task in enumerate(self.config.tasks):
                    task_mask = mask & self._task_idx_onehot(task_idx)
                    task_force_loss = force_loss.masked_fill(~task_mask, 0.0)
                    self.log(
                        f"{task.name}/{prefix}force_loss",
                        self._reduce_loss(
                            task_force_loss,
                            task_mask,
                            reduction=self.config.force_loss_reduction,
                        ),
                        batch_size=batch.num_graphs,
                        sync_dist=True
                    )
        return force_loss, mask

    def _energy_loss(
        self, batch: BaseData, energy: torch.Tensor, prefix
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = batch.task_mask  # (b, h)

        energy_loss = F.l1_loss(energy, batch.y, reduction="none")  # (b, num_tasks)

        if (scale := getattr(batch, "y_scale", None)) is not None:
            energy_loss = energy_loss * scale  # (b, t)
        energy_loss = energy_loss.masked_fill(~mask, 0.0)

        if self.config.log_task_losses:
            with torch.no_grad():
                for task_idx, task in enumerate(self.config.tasks):
                    task_mask = mask & self._task_idx_onehot(task_idx)
                    task_energy_loss = energy_loss.masked_fill(~task_mask, 0.0)
                    self.log(
                        f"{task.name}/{prefix}energy_loss",
                        self._reduce_loss(
                            task_energy_loss,
                            task_mask,
                            reduction=self.config.energy_loss_reduction,
                        ),
                        batch_size=batch.num_graphs,
                        sync_dist=True
                    )

        return energy_loss, mask

    @staticmethod
    def _safe_divide(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        b = b.masked_fill(b == 0.0, 1.0)
        return a / b

    def _reduce_loss(
        self,
        loss: torch.Tensor,
        mask: torch.Tensor,
        reduction: Literal["sum", "mean"],
    ):
        match reduction:
            case "sum":
                loss = reduce(loss, "b t -> ", "sum")
            case "mean":
                # loss = reduce(loss, "b t -> ", "sum") / reduce(mask, "b t -> ", "sum")
                loss = self._safe_divide(
                    reduce(loss, "b t -> ", "sum"),
                    reduce(mask, "b t -> ", "sum"),
                )
            case _:
                raise ValueError(f"Unknown redution: {reduction}")

        return loss

    def compute_losses(
        self, batch: BaseData, energy: torch.Tensor, forces: torch.Tensor, prefix: str = "", scaled=False
    ):
        """
        Compute the energy and force losses and log them.

        Args:
            batch (BaseData): The batch of data.
            energy (torch.Tensor): Predicted energies.
            forces (torch.Tensor): Predicted forces.
            prefix (str): A prefix for logging different configurations.
        """
        # Compute the energy loss
        energy_loss, energy_loss_mask = self._energy_loss(
            batch, energy, prefix
        )  # (b, t), (b, t)
        energy_loss = self._reduce_loss(
            energy_loss, energy_loss_mask, reduction=self.config.energy_loss_reduction
        )
        self.log(f"{prefix}energy_loss", energy_loss, batch_size=batch.num_graphs, sync_dist=True)

        # Compute the force loss
        force_loss, force_loss_mask = self._force_loss(batch, forces, prefix)
        if self.config.structurewise_loss_reduction:
            # Compute the per-structure force loss
            force_loss = scatter(force_loss, batch.batch, dim=0, reduce="sum")  # (b, t)
            force_loss_mask_natoms = scatter(
                force_loss_mask.float(), batch.batch, dim=0, reduce="sum"
            )  # (b, t)
            force_loss = self._safe_divide(force_loss, force_loss_mask_natoms)  # (b, t)
            force_loss_mask = force_loss_mask_natoms > 0.0  # (b, t)
        force_loss = self._reduce_loss(
            force_loss, force_loss_mask, reduction=self.config.force_loss_reduction
        )
        self.log(f"{prefix}force_loss", force_loss, batch_size=batch.num_graphs, sync_dist=True)

        # Combine the losses
        if scaled:
            e_lambd = self.args.e_lambda
            f_lambd = self.args.f_lambda
            loss = e_lambd*energy_loss + f_lambd*force_loss
        else:
            loss = energy_loss + force_loss
        self.log(f"{prefix}loss", loss, batch_size=batch.num_graphs, sync_dist=True)

        return loss


    def _block_energy_loss(
        self, 
        batch: BaseData, 
        student_energy: torch.Tensor, 
        teacher_energy: torch.Tensor, 
        loss_type: str,
        metric_name: str = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = batch.task_mask  # (b, h)

        if loss_type == "mae":
            energy_loss = F.l1_loss(student_energy, teacher_energy.detach(), reduction="none")
        elif loss_type == "mse":
            energy_loss = F.mse_loss(student_energy, teacher_energy.detach(), reduction="none")
        elif loss_type == "huber":
            energy_loss = F.huber_loss(student_energy, teacher_energy.detach(), reduction="none")
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        if (scale := getattr(batch, "y_scale", None)) is not None:
            energy_loss = energy_loss * scale  # (b, t)
        energy_loss = energy_loss.masked_fill(~mask, 0.0)

        if self.config.log_task_losses and metric_name is not None:
            with torch.no_grad():
                for task_idx, task in enumerate(self.config.tasks):
                    task_mask = mask & self._task_idx_onehot(task_idx)
                    task_energy_loss = energy_loss.masked_fill(~task_mask, 0.0)
                    self.log(
                        f"{task.name}/{metric_name}",
                        self._reduce_loss(
                            task_energy_loss,
                            task_mask,
                            reduction=self.config.energy_loss_reduction,
                        ),
                        batch_size=batch.num_graphs,
                        sync_dist=True
                    )

        energy_loss = self._reduce_loss(
            energy_loss, mask, reduction=self.config.energy_loss_reduction
        )

        return energy_loss

    def _block_force_loss(
        self, 
        batch: BaseData, 
        student_forces: torch.Tensor, 
        teacher_forces: torch.Tensor,
        metric_name: str = None
    ) -> torch.Tensor:

        pred: torch.Tensor = rearrange(student_forces, "n p t -> n t p")
        target: torch.Tensor = rearrange(teacher_forces, "n p t -> n t p")

        mask = batch.task_mask  # (b, t)
        mask = mask[batch.batch]  # (n, t)
        if self.config.train_on_free_atoms_only:
            mask = mask & rearrange(~batch.fixed, "n -> n 1")

        force_loss = F.pairwise_distance(pred, target, p=2.0)  # (n, t)

        if (scale := getattr(batch, "force_scale", None)) is not None:
            scale = scale[batch.batch]  # (n, t)
            if self.config.train_on_free_atoms_only:
                scale = scale[~batch.fixed]
            force_loss = force_loss * scale

        if (scale := getattr(batch, "force_scale_node", None)) is not None:
            if self.config.train_on_free_atoms_only:
                scale = scale[~batch.fixed]
            force_loss = force_loss * scale

        force_loss = force_loss.masked_fill(~mask, 0.0)

        if self.config.log_task_losses and metric_name is not None:
            with torch.no_grad():
                for task_idx, task in enumerate(self.config.tasks):
                    task_mask = mask & self._task_idx_onehot(task_idx)
                    task_force_loss = force_loss.masked_fill(~task_mask, 0.0)
                    self.log(
                        f"{task.name}/{metric_name}",
                        self._reduce_loss(
                            task_force_loss,
                            task_mask,
                            reduction=self.config.force_loss_reduction,
                        ),
                        batch_size=batch.num_graphs,
                        sync_dist=True
                    )

        if self.config.structurewise_loss_reduction:
            # Compute the per-structure force loss
            force_loss = scatter(force_loss, batch.batch, dim=0, reduce="sum")  # (b, t)
            force_loss_mask_natoms = scatter(
                mask.float(), batch.batch, dim=0, reduce="sum"
            )  # (b, t)
            force_loss = self._safe_divide(force_loss, force_loss_mask_natoms)  # (b, t)
            mask = force_loss_mask_natoms > 0.0  # (b, t)
        force_loss = self._reduce_loss(
            force_loss, mask, reduction=self.config.force_loss_reduction
        )
        
        return force_loss


    def compute_output_distill_losses(
        self, 
        batch: BaseData, 
        student_energy: torch.Tensor, 
        teacher_energy: torch.Tensor, 
        student_forces: torch.Tensor,  
        teacher_forces: torch.Tensor,  
        scaled=False,
    ):  
        metric_name = "output_distill"
        E_metric_name = f"E_{metric_name}"
        E_distill_loss = self._block_energy_loss(batch, student_energy, teacher_energy, self.config.loss, E_metric_name)
        self.log(E_metric_name, E_distill_loss, batch_size=batch.num_graphs, sync_dist=True)

        F_metric_name = f"F_{metric_name}"
        F_distill_loss = self._block_force_loss(batch, student_forces, teacher_forces, F_metric_name)
        self.log(F_metric_name, F_distill_loss, batch_size=batch.num_graphs, sync_dist=True)

        if scaled:
            self.log(metric_name, (E_distill_loss + F_distill_loss), batch_size=batch.num_graphs, sync_dist=True)
            e_lambd = self.args.e_lambda
            f_lambd = self.args.f_lambda
            loss = e_lambd*E_distill_loss + f_lambd*F_distill_loss
            self.log("scaled_" + metric_name, loss, batch_size=batch.num_graphs, sync_dist=True)
        else:
            loss = E_distill_loss + F_distill_loss
            self.log(metric_name, loss, batch_size=batch.num_graphs, sync_dist=True)

        return loss

    def compute_feature_distill_losses(
        self, batch: BaseData, s_feature_dict: dict, t_feature_dict: dict, split:str = "train"
    ):  
        node_scale = self.args.node_lambda
        edge_scale = self.args.edge_lambda

        loss_functions = {
            "mae": F.l1_loss,
            "mse": F.mse_loss,
            "huber": F.huber_loss,
        }
        loss_function = loss_functions.get(self.config.loss, F.l1_loss)

        batch_size = batch.num_graphs

        # Atom activations
        node_s = s_feature_dict[f'node']
        node_t = t_feature_dict[f'node'] 

        # Edge activations
        if self.args.feature_loss == "e2e" or self.args.feature_loss == "both":
            edge_s = s_feature_dict[f'edge']
            edge_t = t_feature_dict[f'edge'] 


        if self.args.feature_loss == "n2n":
            node_loss = loss_function(node_s, node_t.detach(), reduction="none")
        elif self.args.feature_loss == "e2e":
            edge_loss = loss_function(edge_s, edge_t.detach(), reduction="none")
        else:
            node_loss = loss_function(node_s, node_t.detach(), reduction="none")
            edge_loss = loss_function(edge_s, edge_t.detach(), reduction="none")

        loss = 0
        if self.args.feature_loss == "n2n" or self.args.feature_loss == "both":
            # Reduce the node-level loss to graph-level by averaging the losses for nodes 
            # within the same graph, then compute the overall mean loss across all graphs
            node_loss = scatter(node_loss, batch.batch, dim=0, dim_size=batch_size, reduce="mean")
            node_loss = node_loss.mean()
            self.log("node_loss", node_loss, batch_size=batch_size, sync_dist=True)
            
            loss += (node_scale*node_loss)

        if self.args.feature_loss == "e2e" or self.args.feature_loss == "both":
            # Reduce edge-level losses to node-level by averaging based on connectivity (`idx_t`),
            # then to graph-level using graph indices (`batch.batch`), and finally compute the 
            # mean across all graphs to get a single scalar loss for training.
            n_atoms = batch.atomic_numbers.shape[0]
            idx_t = s_feature_dict["idx_t"]
            edge_loss = scatter(edge_loss, idx_t, dim=0, dim_size=n_atoms, reduce="mean")
            edge_loss = scatter(edge_loss, batch.batch, dim=0, dim_size=batch_size, reduce="mean")
            edge_loss = edge_loss.mean()
            self.log("edge_loss", edge_loss, batch_size=batch_size, sync_dist=True)

            loss += (edge_scale*edge_loss)
        
        self.log("feature_loss", loss, batch_size=batch_size, sync_dist=True)
        return loss

    
    def extract_features(self, batch, t_feature_dict):
        save_path = 'output_storage.pt'

        # Initialize output storage if at the start of training
        if self.trainer.global_step == 0:
            self.output_storage = {}
            for i in range(3, 7):
                self.output_storage[f'out{i}_E'] = []
                self.output_storage[f'out{i}_F'] = []
            self.output_storage['task'] = []

        # Extract task numbers
        task_mask_int = batch.task_mask.to(dtype=torch.int64)
        task_numbers = torch.argmax(task_mask_int, dim=1).detach().cpu().numpy()
        self.output_storage['task'].extend(task_numbers)

        # Extract and store features for each data point
        for i in range(3, 7):
            features_E = t_feature_dict[f'out{i}_E'].detach().cpu()
            features_F = t_feature_dict[f'out{i}_F'].detach().cpu()
            idx_t = t_feature_dict["idx_t"].detach().cpu()

            data_indices = batch.batch.unique()
            for data_idx in data_indices:
                # Get nodes belonging to the current data point
                nodes_in_data = (batch.batch == data_idx).nonzero(as_tuple=True)[0]
                nodes_in_data = nodes_in_data.detach().cpu()

                # Extract the corresponding features for energy
                graph_features_E = features_E[nodes_in_data].numpy()
                graph_features_E = graph_features_E.mean(axis=0)
                self.output_storage[f'out{i}_E'].append(graph_features_E)

                # Determine which edges correspond to the nodes in this data point
                edges_in_data = (idx_t.unsqueeze(1) == nodes_in_data).any(dim=1).nonzero(as_tuple=True)[0]

                # Extract the force features for these edges
                graph_features_F = features_F[edges_in_data].numpy()
                graph_features_F = graph_features_F.mean(axis=0)
                self.output_storage[f'out{i}_F'].append(graph_features_F)

        # Save the output storage to disk at regular intervals and clear it
        if self.trainer.global_step % 100 == 0:  # Save every 100 steps, adjust as needed
            self.save_and_clear_output_storage(save_path)
    
    def save_and_clear_output_storage(self, save_path):
        if os.path.exists(save_path):
            existing_data = torch.load(save_path)
            for key, value in self.output_storage.items():
                if key in existing_data:
                    existing_data[key].extend(value)
                else:
                    existing_data[key] = value
        else:
            existing_data = self.output_storage

        torch.save(existing_data, save_path)
        self.output_storage = {key: [] for key in self.output_storage.keys()}

    
    # def compute_anchor_similarity_layers(
    #     self,
    #     feature_dict: dict,
    #     feature_layer: str = 'int',  # could be 'int' or 'out'
    #     feature_type: str = 'node',  # could be 'node' or 'edge'
    #     prefix: str = 'S_',  # prefix for logging ('S_' for student, 'T_' for teacher)
    # ):
    #     # Initialize total distance loss
    #     metric_name = f"{prefix}{feature_layer}_{feature_type}_anchor_dist"
    #     total_distance_loss = 0.0

    #     # Dynamically get the number of interaction blocks
    #     feature_keys = [key for key in feature_dict.keys() if feature_type in key and f'{feature_layer}_' in key]
    #     max_block_idx = max([int(key.split('_')[1]) for key in feature_keys])

    #     # Identify the keys for all layers based on feature type and max_block_idx
    #     layer_keys = [f"{feature_layer}_{i}_{feature_type}" for i in range(max_block_idx + 1)]

    #     # Anchor feature (we are using the first layer as the anchor)
    #     anchor_key = layer_keys[0]
    #     anchor_feature = feature_dict[anchor_key]

    #     # Loop through all layers and compare them to the anchor layer
    #     for layer_key in layer_keys[1:]:  # start from 1 since 0 is the anchor itself
    #         feature = feature_dict[layer_key]

    #         # Compute Euclidean distance with respect to the anchor
    #         distance = torch.norm(anchor_feature - feature, p=2, dim=-1).mean()

    #         # Log the distance for each layer with respect to the anchor
    #         distance_metric_name = f"{prefix}_{feature_layer}_{feature_type}_dist_{anchor_key}_to_{layer_key}"
    #         self.log(distance_metric_name, distance)

    #         # Accumulate the total distance loss
    #         total_distance_loss += distance

    #     # Log the total distance loss for all layers relative to the anchor
    #     # self.log(metric_name, total_distance_loss)

    #     return total_distance_loss

    def compute_pairwise_distances(
        self,
        feature_dict: dict,
        feature_layer: str = 'int',  # could be 'int' or 'out'
        feature_type: str = 'node',  # could be 'node' or 'edge'
        prefix: str = 'S',  # prefix for logging ('S' for student, 'T' for teacher)
    ):
        # Initialize total distance loss
        metric_name = f"{prefix}_{feature_layer}_{feature_type}_pairwise_dist"
        total_distance_loss = 0.0

        # Dynamically get the number of interaction blocks
        feature_keys = [key for key in feature_dict.keys() if feature_type in key and f'{feature_layer}_' in key]
        max_block_idx = max([int(key.split('_')[1]) for key in feature_keys])

        # Identify the keys for all layers based on feature type and max_block_idx
        layer_keys = [f"{feature_layer}_{i}_{feature_type}" for i in range(max_block_idx + 1)]

        # Loop through all pairs of layers
        for i in range(len(layer_keys)):
            for j in range(i + 1, len(layer_keys)):  # compare distinct pairs only
                feature_i = feature_dict[layer_keys[i]]
                feature_j = feature_dict[layer_keys[j]]

                # Compute Euclidean distance between features
                distance = torch.norm(feature_i - feature_j, p=2, dim=-1).mean()

                # Log the distance for each pair of layers
                layer_i_num = layer_keys[i].split('_')[1]
                layer_j_num = layer_keys[j].split('_')[1]
                distance_metric_name = f"{prefix}_{feature_layer}_{feature_type}_dist_{layer_i_num}_to_{layer_j_num}"
                
                self.log(distance_metric_name, distance, sync_dist=True)

                # Accumulate the total distance loss
                total_distance_loss += distance

        # Log the total distance loss for all pairs
        self.log(metric_name, total_distance_loss, sync_dist=True)

        return total_distance_loss

    def visualize_node_features_2d(
        self, 
        feature_dict, 
        feature_layer='int', 
        feature_type='node', 
        save_dir='results/', 
        n_pca_components=50, 
        n_tsne_components=2,
        prefix: str = 'S',  # prefix for logging ('S' for student, 'T' for teacher)
    ):
        """
        Visualizes and saves the 2D projection of node features using PCA + t-SNE.
        
        Args:
            feature_dict: Dictionary containing node features for different layers.
            feature_layer: The prefix for the layer keys in the feature_dict (e.g., 'int').
            feature_type: The feature type (e.g., 'node' or 'edge').
            save_dir: Directory to save the plots.
            n_pca_components: Number of PCA components to retain before applying t-SNE.
            n_tsne_components: Number of t-SNE components for final projection (usually 2).
        """

        # Dynamically get the number of interaction blocks
        feature_keys = [key for key in feature_dict.keys() if feature_type in key and f'{feature_layer}_' in key]
        max_layer_idx = max([int(key.split('_')[1]) for key in feature_keys])
        
        # Step 1: Load and limit the node features from each layer
        node_features = [feature_dict[f'{feature_layer}_{i}_{feature_type}'].cpu().detach().numpy() for i in range(max_layer_idx + 1)]

        # Concatenate features from all layers and limit the data if needed
        all_features = np.vstack(node_features)

        # Step 2: Apply PCA to reduce to `n_pca_components` dimensions
        pca = PCA(n_components=n_pca_components)
        pca_reduced = pca.fit_transform(all_features)
        
        # Step 3: Apply t-SNE on the PCA-reduced data to further reduce to `n_tsne_components` dimensions
        tsne = TSNE(n_components=n_tsne_components, random_state=0)
        tsne_results = tsne.fit_transform(pca_reduced)

        # Step 4: Split the transformed data back into individual layers
        node_features_tsne_2d = []
        start = 0
        for i in range(max_layer_idx + 1):
            end = start + node_features[i].shape[0]
            node_features_tsne_2d.append(tsne_results[start:end])
            start = end

        # Step 5: Visualize the t-SNE results
        plt.figure(figsize=(10, 8))

        # Plot each layer's t-SNE projection
        for i in range(len(node_features_tsne_2d)):
            layer_2d = node_features_tsne_2d[i].mean(axis=0)  # Use the mean of the 2D points for simplicity
            plt.scatter(layer_2d[0], layer_2d[1], label=f'Layer {i}', s=100)
            plt.text(layer_2d[0] + 0.1, layer_2d[1] + 0.1, f'Layer {i}', fontsize=12)

        # Set plot labels and title
        plt.title(f't-SNE with PCA (n_components={n_pca_components}) of Features')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.legend(loc='best')
        plt.grid(True)
        
        # Step 6: Save the plot using `self.global_step`
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plot_filename = f'{timestamp}_{prefix}_{feature_layer}_{feature_type}_tsne_step_{self.global_step}.png'
        plot_path = os.path.join(save_dir, plot_filename)
        plt.savefig(plot_path)
        plt.close()

        print(f"Plot saved at {plot_path}")

    def visualize_layer_correlations(
        self,
        feature_dict, 
        layer_a_idx: int,  # Index for layer A
        layer_b_idx: int,  # Index for layer B
        feature_layer='int',  # could be 'int' or 'out'
        feature_type='node',  # could be 'node' or 'edge'
        group_size: int = 16,
        save_dir='results/', 
        prefix: str = 'S',  # prefix for logging ('S' for student, 'T' for teacher)
    ):
        """
        Visualizes and saves the correlation heatmap of features between two layers.
        
        Args:
            feature_dict: Dictionary containing node features for different layers.
            layer_a_idx: Index of the first layer (e.g., 0 for Layer 0).
            layer_b_idx: Index of the second layer (e.g., 1 for Layer 1).
            feature_layer: The prefix for the layer keys in the feature_dict (e.g., 'int').
            feature_type: The feature type (e.g., 'node' or 'edge').
            save_dir: Directory to save the plots.
            prefix: Prefix for the log (e.g., 'S' for student or 'T' for teacher).
        """
        
        # Extract node features from both layers
        features_a = feature_dict[f'{feature_layer}_{layer_a_idx}_{feature_type}'].cpu().detach().numpy()
        features_b = feature_dict[f'{feature_layer}_{layer_b_idx}_{feature_type}'].cpu().detach().numpy()

        # Ensure the dimensions match
        if features_a.shape[0] != features_b.shape[0]:
            raise ValueError(f"Layer {layer_a_idx} and Layer {layer_b_idx} must have the same number of nodes.")
        
        # Step 1: Group neighboring features by averaging every `group_size` features
        def group_features(features, group_size):
            num_features = features.shape[1]
            grouped_features = np.mean(features.reshape(-1, num_features // group_size, group_size), axis=2)
            return grouped_features
        
        grouped_a = group_features(features_a, group_size)
        grouped_b = group_features(features_b, group_size)
        
        # Step 2: Compute the correlation matrix between the grouped features of layer A and layer B
        correlation_matrix = np.corrcoef(grouped_a.T, grouped_b.T)[:grouped_a.shape[1], grouped_a.shape[1]:]

        # Step 3: Plot the correlation matrix as a heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=False, cmap="coolwarm", vmin=-1, vmax=1)
        plt.title(f'Correlation Heatmap (Grouped) between Layer {layer_a_idx} and Layer {layer_b_idx}')
        plt.xlabel(f'Layer {layer_b_idx} Grouped Features')
        plt.ylabel(f'Layer {layer_a_idx} Grouped Features')

        # Step 4: Save the plot
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plot_filename = f'{timestamp}_{prefix}_{feature_layer}_{feature_type}_corr_grouped_layer_{layer_a_idx}_{layer_b_idx}.png'
        plot_path = os.path.join(save_dir, plot_filename)
        plt.savefig(plot_path)
        plt.close()

        print(f"Correlation heatmap saved at {plot_path}")


    def visualize_layer_feature_histograms(
        self,
        feature_dict, 
        feature_layer='int',  # could be 'int' or 'out'
        feature_type='node',  # could be 'node' or 'edge'
        model_type: str = 'teacher',  # 'teacher' or 'student'
        save_dir='results/', 
        prefix: str = 'S',  # prefix for logging ('S' for student, 'T' for teacher)
    ):
        """
        Visualizes and saves the histograms of feature values for each layer.
        
        Args:
            feature_dict: Dictionary containing node or edge features for different layers.
            feature_layer: The prefix for the layer keys in the feature_dict (e.g., 'int').
            feature_type: The feature type (e.g., 'node' or 'edge').
            model_type: Either 'teacher' (layers 0-6) or 'student' (layers 0-4).
            save_dir: Directory to save the histograms.
            prefix: Prefix for the log (e.g., 'S' for student or 'T' for teacher).
        """
    
        # Define the number of layers for teacher and student
        max_layer_idx = 6 if model_type == 'teacher' else 4

        # Create a histogram for each layer
        for i in range(max_layer_idx + 1):
            features = feature_dict[f'{feature_layer}_{i}_{feature_type}'].cpu().detach().numpy()

            # Flatten the features for the histogram
            features_flattened = features.flatten()

            # Step 1: Plot the histogram for the current layer
            plt.figure(figsize=(8, 6))
            plt.hist(features_flattened, bins=50, alpha=0.75, color='b')
            plt.title(f'Feature Distribution for Layer {i} ({model_type.capitalize()})')
            plt.xlabel('Feature Values')
            plt.ylabel('Frequency')
            plt.grid(True)

            # Step 2: Save the histogram plot
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            plot_filename = f'{timestamp}_{prefix}_{feature_layer}_{feature_type}_hist_layer_{i}_S{self.global_step}.png'
            plot_path = os.path.join(save_dir, plot_filename)
            plt.savefig(plot_path)
            plt.close()

            print(f"Histogram for Layer {i} saved at {plot_path}")


    def compute_margin_based_loss_closer(
        self,
        feature_dict: dict,
        feature_layer: str = 'int',  # could be 'int' or 'out'
        feature_type: str = 'node',  # could be 'node' or 'edge'
        margin: float = 10.0,  # margin for the distance
        prefix: str = 'S_',  # prefix for logging ('S_' for student, 'T_' for teacher)
    ):
        # Initialize the loss
        metric_name = f"{prefix}_{feature_layer}_{feature_type}_margin_loss"
        total_loss = 0.0

        # Dynamically get the number of interaction blocks
        feature_keys = [key for key in feature_dict.keys() if feature_type in key and f'{feature_layer}_' in key]
        max_block_idx = max([int(key.split('_')[1]) for key in feature_keys])

        # Identify the keys for all layers based on feature type and max_block_idx
        layer_keys = [f"{feature_layer}_{i}_{feature_type}" for i in range(max_block_idx + 1)]

        # Step 1: Pull the second layer close to the first layer by margin 'm'
        feature_1 = feature_dict[layer_keys[0]]  # first layer
        feature_2 = feature_dict[layer_keys[1]]  # second layer

        # Compute the distance between first and second layer
        d_1_2 = torch.norm(feature_1 - feature_2, p=2, dim=-1).mean()

        # Loss to pull second layer closer to first layer
        loss_pull = torch.clamp(d_1_2 - margin, min=0)  # d(1, 2) should be less than m

        # Log the distance and loss
        self.log(f"{prefix}_{feature_layer}_{feature_type}_d_1_2", d_1_2, sync_dist=True)
        self.log(f"{prefix}_{feature_layer}_{feature_type}_loss_pull", loss_pull, sync_dist=True)

        total_loss += loss_pull

        # Step 2: Pull other layers progressively closer to the second layer with increasing margins
        # for i in range(2, len(layer_keys)):  # starting from third layer (i=2)
        #     feature_i = feature_dict[layer_keys[i]]

        #     # Compute distance between second layer and the i-th layer
        #     d_2_i = torch.norm(feature_2 - feature_i, p=2, dim=-1).mean()

        #     # Progressive margin for pulling closer
        #     margin_i = margin * (i - 1)  # 2m, 3m, etc.
            
        #     # Loss to pull the i-th layer closer to the second layer
        #     loss_pull_closer = torch.clamp(d_2_i - margin_i, min=0)  # d(2, i) should be less than i * m

        #     # Log the distance and loss
        #     self.log(f"{prefix}_{feature_layer}_{feature_type}_d_2_{i}", d_2_i)
        #     self.log(f"{prefix}_{feature_layer}_{feature_type}_loss_pull_closer_2_{i}", loss_pull_closer)

        #     total_loss += loss_pull_closer

        # # Log the total loss
        # self.log(metric_name, total_loss)

        return total_loss


    def _rlp_metric(self, config: RLPConfig):
        monitor = config.monitor
        assert monitor is not None, "RLP monitor must be specified."

        metric_prefix = f"val/{self.metric_prefix()}"
        assert monitor.startswith(metric_prefix), f"RLP {monitor=} must start with {metric_prefix}"
        monitor = monitor[len("val/") :]

        return monitor
        

    def _cos_rlp_schedulers(self):
        if (lr_schedulers := self.lr_schedulers()) is None:
            log.warning("No LR scheduler found.")
            return

        if not isinstance(lr_schedulers, list):
            lr_schedulers = [lr_schedulers]

        for scheduler in lr_schedulers:
            # Update to your new scheduler class
            if isinstance(scheduler, LinearWarmupCosineAnnealingRLPLR):
                yield scheduler

    def _on_validation_epoch_end_cos_rlp(self, config: WarmupCosRLPConfig):
        rlp_monitor = self._rlp_metric(config.rlp)
        log.info(f"LR scheduler metrics: {rlp_monitor}")

        metric_value: torch.Tensor | None = None
        for scheduler in self._cos_rlp_schedulers():
            if scheduler.is_in_rlp_stage(self.global_step):
                if metric_value is None:
                    if rlp_monitor == "S_loss" and self.student_loss_history:
                        metric_value = sum(self.student_loss_history) / len(self.student_loss_history)
                        print("RLP: metric_value:", metric_value)
                        self.student_loss_history = []

                log.info(f"LR scheduler is in RLP mode. RLP metric: {metric_value}")
                scheduler.rlp_step(metric_value)

    def _on_train_batch_start_cos_rlp(self):
        for scheduler in self._cos_rlp_schedulers():
            scheduler.on_new_step(self.global_step)

    @override
    def on_validation_epoch_start(self):
        self.student_loss_history = []

    @override
    def on_validation_epoch_end(self):
        match self.config.lr_scheduler:
            case WarmupCosRLPConfig() as config:
                self._on_validation_epoch_end_cos_rlp(config)
            case _:
                pass


    @override
    def training_step(self, batch: BaseData, batch_idx: int):
        with self.log_context(prefix="train/"):
            s_energy, s_forces, s_feature_dict = self(batch)
            if not self.args.pretrain_jmp:
                t_energy, t_forces, t_feature_dict = self.teacher_model(batch)

            loss = 0.0

            # if self.args.store_features:
                # if self.global_step%50 == 0:
                # self.visualize_node_features_2d(t_feature_dict, feature_layer=feature_layer, feature_type=feature_type, prefix="T")
                # self.visualize_node_features_2d(s_feature_dict, feature_layer=feature_layer, feature_type=feature_type, prefix="S")
                # self.visualize_layer_correlations(t_feature_dict, layer_a_idx=0, layer_b_idx=1, feature_layer=feature_layer, feature_type=feature_type, prefix="T")
                # self.visualize_layer_feature_histograms(s_feature_dict, model_type='student', prefix="S")

        
        
            # extract features for visualization
            if self.args.extract_visualization_features:
                self.extract_features(batch, t_feature_dict)
            

            if self.args.distillation_type == "output":
                out_loss = self.compute_output_distill_losses(
                    batch, 
                    student_energy=s_energy, 
                    teacher_energy=t_energy, 
                    student_forces=s_forces,  
                    teacher_forces=t_forces,  
                    scaled=True
                )
                loss += out_loss * self.args.kd_lambda
            elif self.args.distillation_type == "feature":
                feat_loss = self.compute_feature_distill_losses(batch, s_feature_dict, t_feature_dict)
                loss += feat_loss * self.args.kd_lambda
                if self.args.output_loss:
                    loss +=  self.compute_output_distill_losses(
                        batch, 
                        student_energy=s_energy, 
                        teacher_energy=t_energy, 
                        student_forces=s_forces,  
                        teacher_forces=t_forces,
                        scaled=True
                    )
                    self.log(f"combined_loss", loss, batch_size=batch.num_graphs, sync_dist=True)
            elif self.args.distillation_type == "None":
                pass
            else:
                raise ValueError(f"Invalid distillation type: {self.args.distillation_type}. Expected 'int_activation' or 'output'")

            
            # Compute and add supervised loss if supervised_loss is enabled
            if self.args.supervised_loss:
                supervised_loss = self.compute_losses(batch, energy=s_energy, forces=s_forces, prefix="S_", scaled=True)
                loss += supervised_loss
            else:
                with torch.no_grad():
                    self.compute_losses(batch, energy=s_energy.detach(), forces=s_forces.detach(), prefix="S_")


            # Add teacher supervised loss for reference
            if not self.args.pretrain_jmp:
                with torch.no_grad():
                    self.compute_losses(batch, energy=t_energy, forces=t_forces, prefix="T_")

            cloned_batch = copy.deepcopy(batch)
            s_metrics = self.train_metrics(cloned_batch, energy=s_energy, forces=s_forces, prefix="S_")
            self.log_dict(s_metrics, sync_dist=True)

            if not self.args.pretrain_jmp:
                cloned_batch = copy.deepcopy(batch)
                t_metrics = self.teacher_model.train_metrics(cloned_batch, energy=t_energy, forces=t_forces, prefix="T_")
                self.log_dict(t_metrics, sync_dist=True)

            return loss

    @override
    def validation_step(self, batch: BaseData, batch_idx: int):
        with self.log_context(prefix="val/"):
            s_energy, s_forces, s_feature_dict = self(batch)
            if not self.args.pretrain_jmp:
                t_energy, t_forces, t_feature_dict = self.teacher_model(batch)

            with torch.no_grad():
                current_loss = self.compute_losses(batch, energy=s_energy, forces=s_forces, prefix="S_")
                current_loss = current_loss.cpu().detach().item() 
                self.student_loss_history.append(current_loss)

                if not self.args.pretrain_jmp:
                    self.compute_losses(batch, energy=t_energy, forces=t_forces, prefix="T_")

                if self.args.distillation_type == "output":
                    self.compute_output_distill_losses(
                        batch, 
                        student_energy=s_energy, 
                        teacher_energy=t_energy, 
                        student_forces=s_forces,  
                        teacher_forces=t_forces,  
                    )
                elif self.args.distillation_type == "feature":
                    loss = self.compute_feature_distill_losses(batch, s_feature_dict, t_feature_dict)
                    if self.args.output_loss:
                        loss +=  self.compute_output_distill_losses(
                            batch, 
                            student_energy=s_energy, 
                            teacher_energy=t_energy, 
                            student_forces=s_forces,  
                            teacher_forces=t_forces,  
                        )
                        self.log(f"combined_loss", loss, batch_size=batch.num_graphs, sync_dist=True)
                elif self.args.distillation_type == "None":
                    pass
                else:
                    raise ValueError(f"Invalid distillation type: {self.args.distillation_type}. Expected 'int_activation' or 'output'")

            cloned_batch = copy.deepcopy(batch)
            s_metrics = self.val_metrics(cloned_batch, energy=s_energy, forces=s_forces, prefix="S_")
            self.log_dict(s_metrics, sync_dist=True)

            if not self.args.pretrain_jmp:
                cloned_batch = copy.deepcopy(batch)
                t_metrics = self.teacher_model.val_metrics(cloned_batch, energy=t_energy, forces=t_forces, prefix="T_")
                self.log_dict(t_metrics, sync_dist=True)

    @override
    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    def split_parameters(self, pattern_lists: list[list[str]]):
        all_parameters = list(self.parameters())

        parameters: list[list[torch.nn.Parameter]] = []
        for patterns in pattern_lists:
            matching = [
                p for _, p, _ in self.named_parameters_matching_patterns(patterns)
            ]
            parameters.append(matching)
            # remove matching parameters from all_parameters
            all_parameters = [
                p for p in all_parameters if all(p is not m for m in matching)
            ]

        return parameters, all_parameters


    def configure_lr_scheduler(
        self, optimizer: torch.optim.Optimizer
    ) -> LRSchedulerConfigType | None:
        match self.config.lr_scheduler:
            case None:
                return None
            case LinearWarmupCosineAnnealingSchedulerConfig() as config:
                if not (max_steps := config.max_steps):
                    if max_epochs := config.max_epochs:
                        _ = self.trainer.estimated_stepping_batches  # make sure dataloaders are loaded for self.trainer.num_training_batches
                        num_steps_per_epoch = math.ceil(
                            self.trainer.num_training_batches
                            / self.trainer.accumulate_grad_batches
                        )
                        max_steps = max_epochs * num_steps_per_epoch
                    else:
                        max_steps = self.trainer.estimated_stepping_batches
                        assert math.isfinite(max_steps), f"{max_steps=} is not finite"
                        max_steps = int(max_steps)

                    log.critical(f"Setting {max_steps=} by default.")

                optim_lr = float(optimizer.param_groups[0]["lr"])
                min_lr = optim_lr * config.min_lr_factor
                warmup_start_lr = optim_lr * config.warmup_start_lr_factor
                lr_scheduler = LinearWarmupCosineAnnealingLR(
                    optimizer,
                    warmup_epochs=config.warmup_steps,
                    max_epochs=max_steps,
                    warmup_start_lr=warmup_start_lr,
                    eta_min=min_lr,
                    last_epoch=config.last_step,
                )
                return {
                    "scheduler": lr_scheduler,
                    "interval": "step",
                    "frequency": 1,
                    "reduce_on_plateau": False,
                    "strict": True,  # type: ignore
                }

            case WarmupCosRLPConfig() as rlp_config:
                # Set max steps if not defined
                if not (max_steps := rlp_config.max_steps):
                    if max_epochs := rlp_config.max_epochs:
                        _ = self.trainer.estimated_stepping_batches  # ensure dataloaders are loaded
                        num_steps_per_epoch = math.ceil(
                            self.trainer.num_training_batches / self.trainer.accumulate_grad_batches
                        )
                        max_steps = max_epochs * num_steps_per_epoch
                    else:
                        max_steps = self.trainer.estimated_stepping_batches
                        assert math.isfinite(max_steps), f"{max_steps=} is not finite"
                        max_steps = int(max_steps)

                log.critical(f"Setting {max_steps=} for WarmupCosRLPConfig.")

                optim_lr = float(optimizer.param_groups[0]["lr"])
                min_lr = optim_lr * rlp_config.min_lr_factor
                warmup_start_lr = optim_lr * rlp_config.warmup_start_lr_factor

                # Create the RLP scheduler here with step-based logic
                lr_scheduler = LinearWarmupCosineAnnealingRLPLR(
                    optimizer,
                    warmup_steps=rlp_config.warmup_steps,
                    max_steps=max_steps,
                    warmup_start_lr=warmup_start_lr,
                    eta_min=min_lr,
                    rlp_settings=rlp_config.rlp._to_linear_warmup_cos_rlp_dict(),
                    last_epoch=-1,
                )
                
                return {
                    "scheduler": lr_scheduler,
                    "interval": "step",
                    "frequency": 1,
                }


            case _:
                assert_never(self.config.lr_scheduler)



    def configure_optimizers_param_specific_optimizers(
        self, configs: list[ParamSpecificOptimizerConfig]
    ):
        params_list, rest_params = self.split_parameters(
            [c.parameter_patterns for c in configs]
        )
        optimizer = optimizer_from_config(
            [
                *(
                    (
                        self.config.optimizer if c.optimizer is None else c.optimizer,
                        params,
                        c.name or ",".join(c.parameter_patterns),
                    )
                    for c, params in zip(configs, params_list)
                ),
                (self.config.optimizer, rest_params, "rest"),
            ],
            base=self.config.optimizer,
        )

        out: dict[str, Any] = {
            "optimizer": optimizer,
        }

        lr_scheduler_config = self.configure_lr_scheduler(optimizer)
        if lr_scheduler_config:
            out["lr_scheduler"] = lr_scheduler_config

        return out


    @override
    def configure_optimizers(self):
        if self.config.parameter_specific_optimizers is not None:
            return self.configure_optimizers_param_specific_optimizers(
                self.config.parameter_specific_optimizers
            )

        optimizer = optimizer_from_config([(self.config.optimizer, self.parameters())])

        # Setting the initial_lr in each parameter group
        for param_group in optimizer.param_groups:
            param_group['initial_lr'] = param_group['lr']  # Set initial_lr to current lr

        out: OptimizerLRSchedulerConfig = {"optimizer": optimizer}
        if (lr_scheduler := self.configure_lr_scheduler(optimizer)) is not None:
            out["lr_scheduler"] = lr_scheduler

        return out

    def _task_dataset(self, task: TaskConfig, training: bool):
        config = task.val_dataset if not training else task.train_dataset
        dataset = PretrainLmdbDataset(config)
        dataset = wrap_common_dataset(dataset, config)

        # Apply data transform to the dataset
        if (transform := getattr(self, f"{task.name}_transform")) is None:
            raise ValueError(f"Transform not defined for {task.name}")
        transform = cast(
            Callable[[BaseData], BaseData], partial(transform, training=training)
        )

        # Apply normalization to the dataset
        if task.normalization:
            log.info(f"Normalizing {task.name} with {task.normalization}")
            transform = T.compose([transform, T.normalize(task.normalization)])

        dataset = DT.transform(dataset, transform)

        return dataset

    def _construct_fm_datasets(self, training: bool):
        datasets = []
        for task in self.config.tasks:
            datasets.append(self._task_dataset(task, training=training))
        return datasets

    @cache
    def train_dataset(self):
        datasets = self._construct_fm_datasets(training=True)
        self._train_dataset_sizes = [len(d) for d in datasets]
        # if self.config.log_task_steps_and_epochs:
        dataset = MTSampledDataset(
            datasets,
            self.config.mt_dataset,
            ignore_balancing=False,
            num_tasks=len(self.config.tasks),
        )
        dataset = DT.transform(dataset, self.train_data_transform)
        return dataset

    def representative_batch_for_testing(self, *, n: int, start_index: int = 0):
        dataset = self.train_dataset()
        data_list = dataset.representative_batch_for_testing(
            n=n, start_index=start_index
        )
        data_list = [self.train_data_transform(data) for data in data_list]
        return data_list

    @cache
    def val_dataset(self):
        datasets = self._construct_fm_datasets(training=False)
        dataset = MTSampledDataset(
            datasets,
            self.config.mt_dataset,
            ignore_balancing=True,
            num_tasks=len(self.config.tasks),
        )
        dataset = DT.transform(dataset, self.val_data_transform)
        return dataset

    def collate_fn(self, data_list: list[BaseData]):
        return Batch.from_data_list(data_list, exclude_keys=self.config.exclude_keys)

    def distributed_sampler(self, dataset: Dataset, shuffle: bool):
        return DistributedSampler(
            dataset,
            num_replicas=self.trainer.world_size,
            rank=self.trainer.global_rank,
            shuffle=shuffle,
        )

    @override
    def train_dataloader(self):
        dataset = self.train_dataset()
        sampler = self.distributed_sampler(dataset, shuffle=self.config.shuffle_train)
        batch_sampler = BalancedBatchSampler(
            sampler,
            batch_size=self.config.batch_size,
            device=self.device,
        )
        data_loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.collate_fn,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
        )
        return data_loader

    @override
    def val_dataloader(self):
        dataset = self.val_dataset()
        sampler = self.distributed_sampler(dataset, shuffle=self.config.shuffle_val)
        batch_size = self.config.eval_batch_size or self.config.batch_size
        batch_sampler = BalancedBatchSampler(
            sampler,
            batch_size=batch_size,
            device=self.device,
        )
        data_loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.collate_fn,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
        )
        return data_loader

    def _task_config(self, name: str):
        return next((task for task in self.config.tasks if task.name == name), None)

    @staticmethod
    def _to_int(value):
        return int(value.item() if torch.is_tensor(value) else value)

    def train_data_transform(self, data: BaseData):
        data = self.data_transform(data)
        return data

    def val_data_transform(self, data: BaseData):
        data = self.data_transform(data)
        return data

    def data_transform(self, data: BaseData):
        data.y = (
            data.y.float()
            if torch.is_tensor(data.y)
            else torch.tensor(data.y, dtype=torch.float)
        )

        data.fixed = data.fixed.bool()
        data.atomic_numbers = data.atomic_numbers.long()
        data.natoms = self._to_int(data.natoms)
        data.sid = self._to_int(data.sid)
        for graph_type in ["main", "a2a", "a2ee2a", "qint"]:
            key = f"{graph_type}_num_neighbors"
            setattr(data, key, self._to_int(data[key]))

        for attr in ("y", "force"):
            key = f"{attr}_scale"
            if not hasattr(data, key):
                raise ValueError(f"{key=} not found in data")

        # make all tensors contiguous
        for key in data.keys():
            if not torch.is_tensor(data[key]):
                continue

            data[key] = data[key].contiguous()

        return data

    def _process_aint_graph(self, graph: Graph, *, training: bool):
        if self.config.edge_dropout:
            graph["edge_index"], mask = dropout_edge(
                graph["edge_index"],
                p=self.config.edge_dropout,
                training=training,
            )
            graph["distance"] = graph["distance"][mask]
            graph["vector"] = graph["vector"][mask]
            graph["cell_offset"] = graph["cell_offset"][mask]

            if "id_swap_edge_index" in graph:
                graph["id_swap_edge_index"] = graph["id_swap_edge_index"][mask]

        return graph

    def _generate_graphs(
        self,
        data: BaseData,
        cutoffs: Cutoffs,
        max_neighbors: MaxNeighbors,
        pbc: bool,
        *,
        training: bool,
    ):
        aint_graph = generate_graph(
            data, cutoff=cutoffs.aint, max_neighbors=max_neighbors.aint, pbc=pbc
        )
        aint_graph = self._process_aint_graph(aint_graph, training=training)
        subselect = partial(
            subselect_graph,
            data,
            aint_graph,
            cutoff_orig=cutoffs.aint,
            max_neighbors_orig=max_neighbors.aint,
        )
        main_graph = subselect(cutoffs.main, max_neighbors.main)
        aeaint_graph = subselect(cutoffs.aeaint, max_neighbors.aeaint)
        qint_graph = subselect(cutoffs.qint, max_neighbors.qint)

        # We can't do this at the data level: This is because the batch collate_fn doesn't know
        # that it needs to increment the "id_swap" indices as it collates the data.
        # So we do this at the graph level (which is done in the GemNetOC `get_graphs_and_indices` method).
        # main_graph = symmetrize_edges(main_graph, num_atoms=data.pos.shape[0])

        if hasattr(self.config.backbone, "qint_tags"):
            tags = self.config.backbone.qint_tags
        else:
            tags = [0, 1, 2]
        qint_graph = tag_mask(data, qint_graph, tags=tags)

        graphs = {
            "main": main_graph,
            "a2a": aint_graph,
            "a2ee2a": aeaint_graph,
            "qint": qint_graph,
        }

        for graph_type, graph in graphs.items():
            graph["num_neighbors"] = graph["edge_index"].shape[1]
            for key, value in graph.items():
                setattr(data, f"{graph_type}_{key}", value)

        return data

    def _initial_data_transform(self, data: BaseData):
        if not torch.is_tensor(data.y):
            data.y = torch.tensor(data.y)
        data.y = data.y.view(-1)

        return data

    def oc20_transform(self, data: BaseData, *, training: bool):
        data = self._initial_data_transform(data)

        assert (
            config := self._task_config("oc20")
        ) is not None, "OC20 task is not configured"

        # convert back these keys into required format for collation
        data.natoms = int(data.natoms.item() if torch.is_tensor(data) else data.natoms)

        data.atomic_numbers = data.atomic_numbers.long()
        data.tags = data.tags.long()

        data = self._generate_graphs(
            data,
            cutoffs=Cutoffs.from_constant(12.0),
            max_neighbors=MaxNeighbors.from_goc_base_proportions(30),
            pbc=True,
            training=training,
        )

        data.y_scale = config.energy_loss_scale
        data.force_scale = config.force_loss_scale

        return data

    def oc22_transform(self, data: BaseData, *, training: bool):
        data = self._initial_data_transform(data)

        assert (
            config := self._task_config("oc22")
        ) is not None, "OC22 task is not configured"

        # convert back these keys into required format for collation
        data.natoms = int(data.natoms.item() if torch.is_tensor(data) else data.natoms)

        data.atomic_numbers = data.atomic_numbers.long()
        data.tags = data.tags.long()
        try:
            data.y = torch.tensor(float(data.y)).view(-1)
        except BaseException:
            data.y = torch.tensor(float(data.y_relaxed)).view(-1)
        data.name = "oc22"

        data = self._generate_graphs(
            data,
            cutoffs=Cutoffs.from_constant(12.0),
            max_neighbors=MaxNeighbors.from_goc_base_proportions(30),
            pbc=True,
            training=training,
        )

        data.y_scale = config.energy_loss_scale
        data.force_scale = config.force_loss_scale

        return data

    @staticmethod
    def _set_inf_cell(data: BaseData, max_length: float = 1000.0):
        data.cell = (torch.eye(3) * max_length).unsqueeze(dim=0)
        return data

    def ani1x_transform(self, data: BaseData, *, training: bool):
        data = self._initial_data_transform(data)

        assert (
            config := self._task_config("ani1x")
        ) is not None, "ANI1x task is not configured"

        data.y = data.y.view(-1).float()
        if not hasattr(data, "sid"):
            data.sid = data.absolute_idx
        if not hasattr(data, "natoms"):
            data.natoms = data.num_nodes

        # data.fixed = torch.ones(data.natoms)
        data.fixed = torch.zeros(data.natoms, dtype=torch.bool)

        data.tags = 2 * torch.ones(data.natoms)
        data.tags = data.tags.long()
        data.name = "ani1x"

        data = self._set_inf_cell(data)
        data = self._generate_graphs(
            data,
            cutoffs=Cutoffs.from_constant(8.0),
            max_neighbors=MaxNeighbors.from_goc_base_proportions(30),
            pbc=False,
            training=training,
        )

        data.y_scale = config.energy_loss_scale
        data.force_scale = config.force_loss_scale

        return data

    def transition1x_transform(self, data: BaseData, *, training: bool):
        data = self._initial_data_transform(data)

        assert (
            config := self._task_config("transition1x")
        ) is not None, "Transition1x task is not configured"

        data.y = data.y.view(-1).float()
        if not hasattr(data, "sid"):
            data.sid = data.absolute_idx
        if not hasattr(data, "natoms"):
            data.natoms = data.num_nodes

        # data.fixed = torch.ones(data.natoms)
        data.fixed = torch.zeros(data.natoms, dtype=torch.bool)

        data.tags = 2 * torch.ones(data.natoms)
        data.tags = data.tags.long()
        data.name = "transition1x"

        data = self._set_inf_cell(data)
        data = self._generate_graphs(
            data,
            cutoffs=Cutoffs.from_constant(8.0),
            max_neighbors=MaxNeighbors.from_goc_base_proportions(30),
            pbc=False,
            training=training,
        )

        data.y_scale = config.energy_loss_scale
        data.force_scale = config.force_loss_scale

        return data


class TeacherModel(PretrainModel):
    @override
    def metric_prefix(self) -> str:
        return f"T"

    def __init__(self, hparams: TConfig):
        # Call the parent constructor
        super().__init__(hparams)
        
        # Teacher-specific configurations can be set here, if needed
        # For instance, you might want to freeze certain layers
        # or apply other specific settings unique to the teacher model.

        # Ensure the teacher model is always in evaluation mode
        self.eval()
        self.teacher_model = None