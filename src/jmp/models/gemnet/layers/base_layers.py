"""
Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..initializers import he_orthogonal_init
# from loralib.layers import LoRALayer


# Copied from https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# class EmbeddingLoRA(nn.Embedding, LoRALayer):
#     # LoRA implemented in a dense layer
#     def __init__(
#         self,
#         num_embeddings: int,
#         embedding_dim: int,
#         r: int = 0,
#         lora_alpha: int = 1,
#         merge_weights: bool = True,
#         **kwargs
#     ):
#         nn.Embedding.__init__(self, num_embeddings, embedding_dim, **kwargs)
#         LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=0,
#                            merge_weights=merge_weights)
#         # Actual trainable parameters
#         if r > 0:
#             self.lora_A = nn.Parameter(self.weight.new_zeros((r, num_embeddings)))
#             self.lora_B = nn.Parameter(self.weight.new_zeros((embedding_dim, r)))
#             self.scaling = self.lora_alpha / self.r
#             # Freezing the pre-trained weight matrix
#             self.weight.requires_grad = False
#         self.reset_parameters()

#     def reset_parameters(self):
#         nn.Embedding.reset_parameters(self)
#         if hasattr(self, 'lora_A'):
#             # initialize A the same way as the default for nn.Linear and B to zero
#             nn.init.zeros_(self.lora_A)
#             nn.init.normal_(self.lora_B)

#     def train(self, mode: bool = True):
#         nn.Embedding.train(self, mode)
#         if mode:
#             if self.merge_weights and self.merged:
#                 # Make sure that the weights are not merged
#                 if self.r > 0:
#                     self.weight.data -= (self.lora_B @ self.lora_A).transpose(0, 1) * self.scaling
#                 self.merged = False
#         else:
#             if self.merge_weights and not self.merged:
#                 # Merge the weights and mark it
#                 if self.r > 0:
#                     self.weight.data += (self.lora_B @ self.lora_A).transpose(0, 1) * self.scaling
#                 self.merged = True
        
#     def forward(self, x: torch.Tensor):
#         if self.r > 0 and not self.merged:
#             result = nn.Embedding.forward(self, x)
#             after_A = F.embedding(
#                 x, self.lora_A.transpose(0, 1), self.padding_idx, self.max_norm,
#                 self.norm_type, self.scale_grad_by_freq, self.sparse
#             )
#             result += (after_A @ self.lora_B.transpose(0, 1)) * self.scaling
#             return result
#         else:
#             return nn.Embedding.forward(self, x)
            
# # Copied from https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# class LinearLoRA(nn.Linear, LoRALayer):
#     # LoRA implemented in a dense layer
#     def __init__(
#         self, 
#         in_features: int, 
#         out_features: int, 
#         r: int = 0, 
#         lora_alpha: int = 1, 
#         lora_dropout: float = 0.,
#         fan_in_fan_out: bool = False, # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
#         merge_weights: bool = True,
#         **kwargs
#     ):
#         nn.Linear.__init__(self, in_features, out_features, **kwargs)
#         LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
#                            merge_weights=merge_weights)

#         self.fan_in_fan_out = fan_in_fan_out
#         # Actual trainable parameters
#         if r > 0:
#             self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
#             self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
#             self.scaling = self.lora_alpha / self.r
#             # Freezing the pre-trained weight matrix
#             self.weight.requires_grad = False
#         self.reset_parameters()
#         if fan_in_fan_out:
#             self.weight.data = self.weight.data.transpose(0, 1)

#     def reset_parameters(self):
#         nn.Linear.reset_parameters(self)
#         if hasattr(self, 'lora_A'):
#             # initialize B the same way as the default for nn.Linear and A to zero
#             # this is different than what is described in the paper but should not affect performance
#             nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
#             nn.init.zeros_(self.lora_B)

#     def train(self, mode: bool = True):
#         def T(w):
#             return w.transpose(0, 1) if self.fan_in_fan_out else w
#         nn.Linear.train(self, mode)
#         if mode:
#             if self.merge_weights and self.merged:
#                 # Make sure that the weights are not merged
#                 if self.r > 0:
#                     self.weight.data -= T(self.lora_B @ self.lora_A) * self.scaling
#                 self.merged = False
#         else:
#             if self.merge_weights and not self.merged:
#                 # Merge the weights and mark it
#                 if self.r > 0:
#                     self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling
#                 self.merged = True       

#     def forward(self, x: torch.Tensor):
#         def T(w):
#             return w.transpose(0, 1) if self.fan_in_fan_out else w
#         if self.r > 0 and not self.merged:
#             result = F.linear(x, T(self.weight), bias=self.bias)            
#             result += (self.lora_dropout(x) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
#             return result
#         else:
#             return F.linear(x, T(self.weight), bias=self.bias)

# class DenseLoRA(nn.Module):
#     """
#     Combines dense layer with scaling for silu activation.

#     Arguments
#     ---------
#     in_features: int
#         Input embedding size.
#     out_features: int
#         Output embedding size.
#     bias: bool
#         True if use bias.
#     activation: str
#         Name of the activation function to use.
#     """

#     def __init__(
#         self,
#         in_features,
#         out_features,
#         bias=False,
#         activation=None,
#         lora_rank: int = 0, 
#         lora_alpha: int = 1, 
#         scale_dim: bool = False,
#         *,
#         dropout: float | None,
#     ):
#         super().__init__()

#         self.scale_dim = scale_dim

#         self.linear = LinearLoRA(in_features, out_features, r=lora_rank, lora_alpha=lora_alpha, bias=bias)
#         self.reset_parameters()

#         if isinstance(activation, str):
#             activation = activation.lower()
#         if activation in ["scaled_silu", "scaled_swish"]:
#             self.activation = ScaledSiLU()
#         elif activation in ["silu", "swish"]:
#             self.activation = nn.SiLU()
#         elif activation is None:
#             self.activation = nn.Identity()
#         else:
#             raise NotImplementedError(
#                 "Activation function not implemented for GemNet (yet)."
#             )

#         self.dropout = nn.Dropout(dropout) if dropout is not None else nn.Identity()

#     def reset_parameters(
#         self,
#         initializer=he_orthogonal_init,
#     ):
#         initializer(self.linear.weight)
#         if self.linear.bias is not None:
#             _ = self.linear.bias.data.fill_(0)

#     def forward(self, x):
#         x = self.linear(x)
#         x = self.activation(x)
#         x = self.dropout(x)
#         if self.scale_dim:
#             x = x * (self.linear.weight.shape[1] ** -0.5)
#         return x


class Dense(nn.Module):
    """
    Combines dense layer with scaling for silu activation.

    Arguments
    ---------
    in_features: int
        Input embedding size.
    out_features: int
        Output embedding size.
    bias: bool
        True if use bias.
    activation: str
        Name of the activation function to use.
    """

    def __init__(
        self,
        in_features,
        out_features,
        bias=False,
        activation=None,
        scale_dim: bool = False,
        *,
        dropout: float | None,
    ):
        super().__init__()

        self.scale_dim = scale_dim

        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.reset_parameters()

        if isinstance(activation, str):
            activation = activation.lower()
        if activation in ["scaled_silu", "scaled_swish"]:
            self.activation = ScaledSiLU()
        elif activation in ["silu", "swish"]:
            self.activation = nn.SiLU()
        elif activation is None:
            self.activation = nn.Identity()
        else:
            raise NotImplementedError(
                "Activation function not implemented for GemNet (yet)."
            )

        self.dropout = nn.Dropout(dropout) if dropout is not None else nn.Identity()

    def reset_parameters(
        self,
        initializer=he_orthogonal_init,
    ):
        initializer(self.linear.weight)
        if self.linear.bias is not None:
            _ = self.linear.bias.data.fill_(0)

    def forward(self, x):
        x = self.linear(x)
        x = self.activation(x)
        x = self.dropout(x)
        if self.scale_dim:
            x = x * (self.linear.weight.shape[1] ** -0.5)
        return x


class ScaledSiLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_factor = 1 / 0.6
        self._activation = nn.SiLU()

    def forward(self, x):
        return self._activation(x) * self.scale_factor


class ResidualLayer(nn.Module):
    """
    Residual block with output scaled by 1/sqrt(2).

    Arguments
    ---------
    units: int
        Input and output embedding size.
    nLayers: int
        Number of dense layers.
    layer: nn.Module
        Class for the layers inside the residual block.
    layer_kwargs: str
        Keyword arguments for initializing the layers.
    """

    def __init__(
        self,
        units: int,
        nLayers: int = 2,
        layer: Callable[..., nn.Module] = Dense,
        **layer_kwargs,
    ):
        super().__init__()

        self.dense_mlp = nn.Sequential(
            *[
                layer(in_features=units, out_features=units, bias=False, **layer_kwargs)
                for _ in range(nLayers)
            ]
        )
        self.inv_sqrt_2 = 1 / math.sqrt(2)

    def forward(self, input):
        x = self.dense_mlp(input)
        x = input + x
        x = x * self.inv_sqrt_2
        return x
