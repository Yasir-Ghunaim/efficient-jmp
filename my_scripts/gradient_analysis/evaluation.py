import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
from inputs_and_activations import InputsAndActivations
import numpy as np

def extract_and_save_gradients(model, model_name, data_loader, save_path='gradients.pt'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model_name == "gemnet":
        target_layers = [block for block in model.backbone.out_blocks]  # GemNet interaction blocks
    elif model_name == "equiformer_v2":
        target_layers = [block for block in model.backbone.blocks]  # EquiformerV2 transformer blocks

    model = model.eval()
    inputs_and_activations = InputsAndActivations(model, target_layers, None)
    grad_list, grad_list_F = [], []
    
    for j, batch in tqdm(enumerate(data_loader), desc="Processing batches"):
        model.zero_grad()
        batch = batch.to(device)

        preds = inputs_and_activations(batch)
        energy = preds[0]
        forces = preds[1]
        loss = model.compute_losses(batch, energy, forces)

        block_grads, block_grads_F = [], []
        total_grad_norm, total_grad_norm_F = 0, 0  # Track sum of gradient norms for normalization

        for i, activation in enumerate(inputs_and_activations.activations):
            if model_name == "gemnet":
                activation_E, activation_F = activation  # Unpack energy and force activations
                grad_E = torch.autograd.grad(loss, activation_E, retain_graph=True)[0]
                grad_F = torch.autograd.grad(loss, activation_F, retain_graph=True)[0]

                # Compute Grad-CAM Weights
                weights_E = torch.mean(torch.abs(grad_E), dim=0)
                weights_F = torch.mean(torch.abs(grad_F), dim=0)

                # Compute Grad-CAM activations separately
                gradcam_E = torch.relu(torch.einsum('c,bc->bc', weights_E, activation_E)).detach().cpu()
                gradcam_F = torch.relu(torch.einsum('c,bc->bc', weights_F, activation_F)).detach().cpu()

                # Normalize per block
                grad_norm_E = torch.norm(gradcam_E).item()
                grad_norm_F = torch.norm(gradcam_F).item()
                total_grad_norm += grad_norm_E
                total_grad_norm_F += grad_norm_F

                block_grads.append(gradcam_E)
                block_grads_F.append(gradcam_F)

            elif model_name == "equiformer_v2":  # EquiformerV2 (Single activation case)
                grad = torch.autograd.grad(loss, activation, retain_graph=(i < len(target_layers) - 1))[0]
                
                # Compute Grad-CAM Weights
                weights = torch.mean(torch.abs(grad), dim=(0, 1))  # Averaging across batch & spatial dims

                # Compute Grad-CAM activation
                gradcam = torch.relu(torch.einsum('c,afc->afc', weights, activation)).detach().cpu()

                # Normalize per block
                grad_norm = torch.norm(gradcam).item()
                total_grad_norm += grad_norm
                block_grads.append(gradcam)  # Store EquiformerV2 activations in Energy list

        # Normalize all blocks using total gradient norm
        if model_name == "gemnet":
            block_grads = [g / total_grad_norm for g in block_grads]  
            block_grads_F = [g / total_grad_norm_F for g in block_grads_F]  
        elif model_name == "equiformer_v2":
            block_grads = [g / total_grad_norm for g in block_grads]  

        # Stack and reshape as before
        stacked_blocks = torch.stack(block_grads).view(len(block_grads), -1).permute(1, 0)
        grad_list.append(stacked_blocks)

        if model_name == "gemnet":
            stacked_blocks_F = torch.stack(block_grads_F).view(len(block_grads_F), -1).permute(1, 0)
            grad_list_F.append(stacked_blocks_F)

    # Final processing for both models
    grads = torch.cat(grad_list, dim=0).mean(dim=0)  # Take mean across samples
    block_grads = [g.squeeze(0) for g in torch.split(grads, 1, dim=0)]


    if model_name == "gemnet":
        grads_F = torch.cat(grad_list_F, dim=0).mean(dim=0)
        block_grads_F = [g.squeeze(0) for g in torch.split(grads_F, 1, dim=0)]

        block_grads_total = [e + f for e, f in zip(block_grads, block_grads_F)]
        torch.save(block_grads_total, save_path)
    else:
        torch.save(block_grads, save_path)
    print(f"Gradients saved to {save_path}")

def load_and_visualize_gradients(load_path, model_name, dataset_name, target_name):
    block_grads = torch.load(load_path)
    num_blocks = len(block_grads)
    print(f"Loaded gradients of size: {num_blocks}")

    # block_names = [f'block {i+1}' for i in range(num_blocks)]
    block_names = [f'$f_{i+1}$' for i in range(num_blocks)]
    average_gradients = [block_grad.mean().item() for block_grad in block_grads]

    print('Sum of average gradients:', sum(average_gradients))
    # plt.style.use(['science', 'no-latex'])


    average_gradients = np.array(average_gradients)
    sum_norm = average_gradients / average_gradients.sum()
    average_gradients = sum_norm

    # Plot the bar chart
    plt.figure(figsize=(10, 4))
    # plt.title(f'Block Importance for {model_name}', fontsize=20)
    plt.bar(block_names, average_gradients, color='#27666E')
    plt.xlabel('Blocks', fontsize=18)
    plt.ylabel('Relevance', fontsize=18)
    plt.xticks(rotation=0, fontsize=16)
    plt.yticks(fontsize=16)

    plt.minorticks_off()
    plt.tick_params(axis='x', which='both', top=False)
    plt.tick_params(axis='y', which='both', right=False)


    plt.tight_layout()

    plt.savefig(f'results/{dataset_name}_{target_name}_{model_name}_gradient_impacts.png', dpi=300)
    plt.close()
    print(f"Visualization saved to results/{dataset_name}_{target_name}_{model_name}_gradient_impacts.png")
