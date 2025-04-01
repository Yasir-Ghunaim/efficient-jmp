import copy
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse

import torch
import torch.nn.functional as F

from jmp.utils.finetune_state_dict import (
    filter_state_dict,
    retreive_state_dict_for_finetuning,
)

from utils import val_dataloader, get_pretrained_model_config

from evaluation import (
    extract_and_save_gradients,
    load_and_visualize_gradients
)

def main():
    parser = argparse.ArgumentParser(description="Gradient extraction for model interpretation.")
    parser.add_argument('--model_name', type=str, choices=["gemnet", "equiformer_v2"], required=True, help="Model name")
    args = parser.parse_args()

    model_name = args.model_name

    batch_size = 1
    config_args = argparse.Namespace(
        num_workers=6,
        uniform=True,
        pretrain_jmp=False,
        distillation_type="None",
        feature_layer="None",
        extract_visualization_features=None
    )
    dataset_name = "Pretraining"
    target = "upstream"
    config, init_model, ckpt_path = get_pretrained_model_config(model_name, config_args)

    config.batch_size = batch_size

    # Initialize the model
    model = init_model(config)

    if model_name == "gemnet":
        state_dict = retreive_state_dict_for_finetuning(
            ckpt_path, load_emas=config.meta.get("ema_backbone", False)
        )
        embedding = filter_state_dict(state_dict, "embedding.")
        backbone = filter_state_dict(state_dict, "backbone.")
        output = filter_state_dict(state_dict, "output.")
        model.load_backbone_state_dict(
            backbone=backbone, embedding=embedding, output=output, strict=True
        )

    elif model_name == "equiformer_v2":
        state_dict = torch.load(ckpt_path)["state_dict"]
        model.load_state_dict(state_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    val_dataset = model.val_dataset()
    val_loader = val_dataloader(config, val_dataset, device)

    gradients_filename = f"{model_name}_gradients.pt"
    extract_and_save_gradients(model, model_name, val_loader, save_path=gradients_filename)
    load_and_visualize_gradients(gradients_filename, model_name, dataset_name, target)


if __name__ == "__main__":
    main()