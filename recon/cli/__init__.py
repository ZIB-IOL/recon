"""Command-line entrypoints for the RECON reproduction repo."""

from __future__ import annotations

import os

# Avoid Intel OpenMP SHM issues in constrained environments.
os.environ.setdefault("KMP_DISABLE_SHM", "1")

