"""
Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""

import argparse
import pickle
from functools import cache
from pathlib import Path

import multiprocess as mp
import numpy as np
import torch
from jmp.datasets.pretrain_lmdb import PretrainDatasetConfig, PretrainLmdbDataset
from torch_scatter import scatter
from tqdm import tqdm


def _linref(args: argparse.Namespace):
    @cache
    def dataset():
        return PretrainLmdbDataset(PretrainDatasetConfig(src=args.src))

    def extract_data(idx):
        data = dataset()[idx]
        x = (
            scatter(
                torch.ones(data.atomic_numbers.shape[0]),
                data.atomic_numbers.long(),
                dim_size=100,
            )
            .long()
            .numpy()
        )
        y = data.energy
        return (x, y)

    pool = mp.Pool(args.num_workers)
    indices = range(len(dataset()))


    outputs = list(tqdm(pool.imap(extract_data, indices), total=len(indices)))

    features = [x[0] for x in outputs]
    targets = [x[1] for x in outputs]

    X = np.vstack(features)
    y = targets

    coeff = np.linalg.lstsq(X, y, rcond=None)[0]
    np.savez_compressed(args.out_path, coeff=coeff)
    print(f"Saved linear reference coefficients to {args.out_path}")


def main():
    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(dest="subcommand")

    linref_parser = subparsers.add_parser("linref")
    linref_parser.add_argument("--src", type=Path, required=True)
    linref_parser.add_argument("--out_path", type=Path, required=True)
    linref_parser.add_argument("--num_workers", type=int, default=32)
    linref_parser.set_defaults(fn=_linref)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
