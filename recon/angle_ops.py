# angle_ops.py
"""Common circular-geometry helper functions shared across RECON/IE-AE code.

All angles are in **degrees**. The helpers wrap angles to (−180°, 180°],
convert between endpoint and (µ, θ) parameterisations, and compute wrapped
differences.
"""

from __future__ import annotations

import torch

__all__ = [
    "wrap_deg_t",
    "ab_to_mu_theta_torch",
    "mu_theta_to_ab_torch",
    "circ_diff_deg_t",
]


def wrap_deg_t(x: torch.Tensor) -> torch.Tensor:
    """Wrap tensor of degrees to (−180, 180]."""
    return ((x + 180.0) % 360.0) - 180.0


def ab_to_mu_theta_torch(a_deg: torch.Tensor, b_deg: torch.Tensor):
    """Convert endpoints (a, b) of the short arc to (µ, θ_half)."""
    delta = wrap_deg_t(b_deg - a_deg)
    theta = torch.abs(delta) * 0.5
    mu = wrap_deg_t(a_deg + 0.5 * delta)
    return mu, theta


def mu_theta_to_ab_torch(mu_deg: torch.Tensor, theta_deg: torch.Tensor):
    """Return canonical endpoints (a, b) for given (µ, θ_half)."""
    a = wrap_deg_t(mu_deg - theta_deg)
    b = wrap_deg_t(mu_deg + theta_deg)
    return a, b


def circ_diff_deg_t(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Smallest signed difference x − y on the circle (deg)."""
    rad = torch.deg2rad(x - y)
    return torch.rad2deg(torch.atan2(torch.sin(rad), torch.cos(rad)))

