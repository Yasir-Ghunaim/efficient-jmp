# Towards Faster and More Compact Foundation Models for Molecular Property Prediction

## Introduction
This repository supports the paper "Towards Faster and More Compact Foundation Models for Molecular Property Prediction", which investigates model compression techniques such as block reduction and knowledge distillation for enhancing the efficiency of large-scale pretrained models like JMP-L. Our work reveals that later blocks in the interaction stack contribute less to performance and can be pruned with minimal accuracy drop. We provide implementations for block relevance analysis, pruning, distillation, and downstream evaluation.


## Installation
To set up the conda environment:
```bash
conda env create -f environment.yml -n efficient_jmp
conda activate efficient_jmp
pip install -e .
```

## Datasets and Checkpoints
For all datasets and checkpoints, the root directory is defined in the `global_config.yaml` file located in the main directory. Update the `root_path` value in this file if needed:
```yaml
# global_config.yaml
root_path: "/path/to/your/root_path"
```

Expected structure under `<root_path>`:
- Datasets: `<root_path>/datasets`
- Checkpoints: `<root_path>/checkpoints`


### Pre-training Datasets
Follow the instructions in the [Joint Multi-domain Pre-Training (JMP)](https://github.com/facebookresearch/JMP/blob/main/README.md) repository to install and preprocess the pretraining datasets: OC20, OC22, ANI-1x, and Transition-1x.


### Fine-tuning Datasets
Download the downstream datasets with the following commands:
- rMD17: `python -m jmp.datasets.finetune.rmd17 download --destination <root_path>/datasets/rmd17/`
- QM9: `python -m jmp.datasets.finetune.qm9 download --destination <root_path>/datasets/qm9/`
- MD22: `python -m jmp.datasets.finetune.md22 download --destination <root_path>/datasets/md22/`
- QMOF: `python -m jmp.datasets.finetune.qmof download --destination <root_path>/datasets/qmof/`
- SPICE: `python -m jmp.datasets.finetune.spice download --destination <root_path>/datasets/spice/`

## Pre-trained Checkpoints
Download the available pre-trained checkpoints for JMP:
- [JMP-S](https://jmp-iclr-datasets.s3.amazonaws.com/jmp-s.pt)
- [JMP-L](https://jmp-iclr-datasets.s3.amazonaws.com/jmp-l.pt)

Download the checkpoints for EquiformerV2 (for the experiments in the appendix):
- [EquiformerV2 (31M)](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_06/oc20/s2ef/eq2_31M_ec4_allmd.pt)
- [EquiformerV2 (83M)](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_06/oc20/s2ef/eq2_83M_2M.pt)
- [EquiformerV2 (153M)](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_06/oc20/s2ef/eq2_153M_ec4_allmd.pt)

These files should be saved under `<root_path>/checkpoints/<model_name>`, where:
- `root_path` is the directory containing datasets and checkpoints.
- `model_name` should be set to `"JMP"` for JMP checkpoints or `"EquiformerV2"` for the EquiformerV2 model.


## Experiments 

### Block Relevance Analysis

To analyze the contribution of each block using GradCAM:
```bash
cd my_scripts/gradient_analysis
python run_analysis.py --model_name gemnet

```
This generates per-block importance scores used for pruning decisions.

### Distillation during Pre-training
To reproduce our distillation experiments during pre-training, run:
```bash
cd my_scripts/experiments
bash run_pretrain_distill_gemnet.sh
```
In the script, set the `num_blocks_reduced` variable to the desired number of blocks (e.g., from 5 to 2). Upon completion, the best validation checkpoint will be stored in `my_scripts/lightning_logs/<wandb_run_id>`. where <wandb_run_id> corresponds to the WandB run associated with the experiment.

**Important:**  
After distillation finishes, move the best checkpoint to:
```bash
<root_path>/checkpoints/JMP/jmp-l-<num_blocks_reduced>B.ckpt
```
Replace <num_blocks_reduced> with the number of blocks used in the distilled model.


### Fine-Tuning Instructions
We provide dedicated scripts in `my_scripts/experiments` for fine-tuning on each downstream task: **rMD17**, **QM9**, **MD22**, **QMOF**, and **SPICE**.

To fine-tune on a specific task (e.g., `rMD17`), run:

```bash
cd my_scripts/experiments
bash run_finetune_rmd17.sh
```

You can configure the type of fine-tuning by passing the following flags:


- Block Reduction (BR)
Set the number of blocks to use (e.g., 5 blocks):
```bash
--num_blocks 5
```

- Block Reduction with Random MLP (BR/RandomMLP)
Use the reduced number of blocks (e.g., 5 blocks) and enable random MLP weights:
```bash
--num_blocks 5 \
--random_weights
```

- Knowledge Distillation (KD)
Use the reduced number of blocks and load the distilled checkpoint:
```bash
--num_blocks 5 \
--distillation
```


## License
This project follows the same license as JMP:

The majority of JMP is CC-BY-NC licensed, as found in the `LICENSE` file. However, portions of the project are available under separate license terms:

- The ASE library is licensed under the GNU Lesser General Public License v2.1.
- PyTorch Lightning and TorchMetrics are licensed under the Apache License 2.0.
- DeepChem is licensed under the MIT License.
- RDKit is licensed under the BSD 3-Clause License.
- Biopython is licensed under the Biopython License Agreement.
- Pydantic is licensed under the MIT License.
- MatBench is licensed under the MIT License.
- Submitit is licensed under the MIT License.
- Model implementations are based on the Open Catalyst Project and are licensed under the MIT License.
- EMA implementation is based on the NeMo's implementation and is licensed under the Apache License 2.0.

## Citation
TBD