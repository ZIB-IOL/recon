from __future__ import annotations

from e3nn.o3 import Irreps

from recon.geom.models import IEDecoder, IEEncoder


def initialize_ieae(config, device: str = "cuda"):
    """Initialize the IE-AE (encoder+decoder) on graphs."""
    hidden_irreps = Irreps(config.hidden_irreps)
    encoder = IEEncoder(
        hidden_irreps=hidden_irreps,
        num_layers=config.num_layers,
        norm=config.norm,
        d_inv=config.d_inv,
        d_eq=config.d_eq,
        d_inv_out=config.d_inv_proj,
        use_translation=True,
    ).to(device)

    decoder = IEDecoder(
        z_inv_dim=config.d_inv_proj,
        max_num_nodes=config.max_num_nodes,
        atom_type_num=5,
        hidden_dim=config.hidden_dim_decoder,
        num_res_blocks=config.num_res_blocks,
        dropout_prob=config.dropout_prob,
    ).to(device)
    return encoder, decoder

