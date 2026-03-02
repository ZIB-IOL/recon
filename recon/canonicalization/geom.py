from __future__ import annotations

import torch
from torch_geometric.data import Batch

from recon.geom.data.data_processing import get_O3_attr


def _rotate_positions_batch(pos: torch.Tensor, R: torch.Tensor, batch_idx: torch.Tensor):
    """Rotate node positions with graph-specific rotation matrices.

    pos: (N,3)
    R:   (G,3,3)
    batch_idx: (N,) mapping each node to its graph id.
    """
    R_nodes = R[batch_idx]
    pos_exp = pos.unsqueeze(1)
    pos_rot = torch.matmul(pos_exp, R_nodes).squeeze(1)
    return pos_rot


@torch.no_grad()
def canonicalize_recon_graphs(data, ie_encoder, centering_predictor, *, lmax_attr: int = 3):
    """Canonicalize a PyG Data/Batch with RECON (graphs).

    Returns a clone with:
    - rotated `.pos`
    - recomputed `.edge_attr`, `.node_attr`, `.additional_message_features`
    """
    if not isinstance(data, Batch):
        data_b = Batch.from_data_list([data])
        single = True
    else:
        data_b = data
        single = False

    _z, R_rel, _t = ie_encoder(data_b)
    R_gamma = centering_predictor(data_b)
    R_abs = torch.matmul(R_rel, R_gamma)

    pos_rot = _rotate_positions_batch(data_b.pos, R_abs, data_b.batch)

    edge_attr, node_attr, edge_dist = get_O3_attr(pos_rot, data_b.edge_index, lmax_attr=lmax_attr)

    out = data_b.clone()
    out.pos = pos_rot
    out.edge_attr = edge_attr
    out.node_attr = node_attr
    out.additional_message_features = edge_dist

    if single:
        return out.to_data_list()[0]
    return out

