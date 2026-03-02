from __future__ import annotations

import os
import sys

# Allow running as a script: `python recon/cli/train_images.py ...`
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from recon.images.train import main


if __name__ == "__main__":
    main()

