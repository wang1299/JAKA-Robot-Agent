"""Locations for the source checkout. Hardware data stays out of the package."""

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE.parents[1]
CONFIGS = PROJECT_ROOT / "configs"
FRONTEND = PROJECT_ROOT / "frontend"
VISION_UI = FRONTEND / "vision"
MAPPING_UI = FRONTEND / "mapping"
ATLAS_ROOT = (
    Path(os.getenv("JAKA_ATLAS_ROOT") or Path.home() / "jaka-atlas-gpu").expanduser().resolve()
)
