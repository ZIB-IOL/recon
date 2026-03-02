from __future__ import annotations

import torch
import torchvision.transforms.functional as TF

from recon.utils.checkpoints import normalize_angle_degrees_tensor


def _rotate_batch(x: torch.Tensor, angles_deg: torch.Tensor) -> torch.Tensor:
    """Rotate each image in a batch by its corresponding angle.

    TF.rotate does not support batched operation, so we loop over samples.
    """
    return torch.stack([
        TF.rotate(img, angle=-ang.item(), interpolation=TF.InterpolationMode.BILINEAR)
        for img, ang in zip(x, angles_deg)
    ])


def _get_relative_pose(ssl_model, x: torch.Tensor) -> torch.Tensor:
    """Extract relative pose g_rel (degrees) from the encoder."""
    _, v = ssl_model.encoder(x)
    rot_rel = ssl_model.get_rotation_matrix(v)
    g_rel_deg = ssl_model.get_degrees(rot_rel).squeeze()
    if g_rel_deg.ndim == 0:
        g_rel_deg = g_rel_deg.unsqueeze(0)
    return g_rel_deg


@torch.no_grad()
def canonicalize_ieae_images(x: torch.Tensor, ssl_model) -> torch.Tensor:
    """Canonicalize using only the relative pose g_rel (IE-AE baseline).

    This removes the encoder-estimated rotation but does NOT account for the
    centering offset gamma, so it maps to an arbitrary canonical rather than
    the upright canonical.
    """
    g_rel_deg = _get_relative_pose(ssl_model, x)
    return _rotate_batch(x, g_rel_deg)


@torch.no_grad()
def canonicalize_recon_images(x: torch.Tensor, ssl_model) -> torch.Tensor:
    """Canonicalize using the absolute pose g_abs = g_rel - gamma (RECON).

    Combines the relative pose from the encoder with the centering offset
    from the gamma predictor to recover the upright canonical orientation.
    """
    g_rel_deg = _get_relative_pose(ssl_model, x)

    gamma_deg = ssl_model.gamma_predictor(x).squeeze()
    if gamma_deg.ndim == 0:
        gamma_deg = gamma_deg.unsqueeze(0)

    g_abs_deg = normalize_angle_degrees_tensor(g_rel_deg, gamma_deg)
    return _rotate_batch(x, g_abs_deg)

