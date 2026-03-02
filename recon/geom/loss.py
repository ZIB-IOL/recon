from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_scatter import scatter_add


def pad_batch_data(data, device, max_num_nodes=29):
    """Pad batch data to handle variable-sized graphs in loss computation."""
    num_graphs = data.batch.max().item() + 1
    node_counts = scatter_add(torch.ones_like(data.batch, dtype=torch.int), data.batch, dim=0, dim_size=num_graphs).to(device)

    mask = (torch.arange(max_num_nodes, device=device).unsqueeze(0) < node_counts.unsqueeze(1))

    original_pos_padded = torch.zeros(num_graphs, max_num_nodes, 3, device=device)
    original_atom_labels_padded = torch.zeros(num_graphs, max_num_nodes, dtype=torch.long, device=device)

    for i in range(num_graphs):
        N_i = min(node_counts[i].item(), max_num_nodes)
        if N_i > 0:
            mask_i = data.batch == i
            original_pos_padded[i, :N_i] = data.pos[mask_i][:N_i]
            original_atom_labels_padded[i, :N_i] = data.x[mask_i][:N_i].argmax(dim=-1)

    return original_pos_padded, original_atom_labels_padded, mask


def compute_losses(encoder, decoder, data, max_num_nodes, loss_weight_pretrain, loss_weight_group, delta=0.1):
    """Compute reconstruction losses for positions and atom types."""
    z_inv, R, t = encoder(data)
    canon_pos, canon_atom_logits = decoder(z_inv)
    reconstructed_pos = torch.matmul(canon_pos, R.transpose(1, 2)) + t.unsqueeze(1)

    original_pos_padded, original_atom_labels_padded, mask = pad_batch_data(data=data, max_num_nodes=max_num_nodes, device=data.pos.device)

    mask_flat = mask.view(-1)
    valid_indices = mask_flat.nonzero(as_tuple=True)[0]

    pos_loss = F.l1_loss(reconstructed_pos.view(-1, 3)[valid_indices], original_pos_padded.view(-1, 3)[valid_indices])
    atom_loss = F.cross_entropy(
        canon_atom_logits.view(-1, canon_atom_logits.size(-1))[valid_indices],
        original_atom_labels_padded.view(-1)[valid_indices],
    )

    relative_loss = torch.tensor(0.0, device=data.pos.device)
    total_loss = loss_weight_pretrain * pos_loss + atom_loss + loss_weight_group * relative_loss
    return total_loss, pos_loss, atom_loss, relative_loss


def train_step_standard(encoder, decoder, data, config, optimizer):
    """Perform a single training step with standard precision."""
    total_loss, pos_loss, atom_loss, relative_loss = compute_losses(
        encoder=encoder,
        decoder=decoder,
        data=data,
        max_num_nodes=config.max_num_nodes,
        loss_weight_pretrain=config.loss_weight_pretrain,
        loss_weight_group=config.loss_weight_group,
    )
    if not torch.isfinite(total_loss):
        return total_loss, pos_loss, atom_loss, relative_loss, True
    total_loss.backward()
    optimizer.step()
    return total_loss, pos_loss, atom_loss, relative_loss, False

