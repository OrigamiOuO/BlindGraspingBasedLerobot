"""
Tactile simulation configuration dataclass.

All tactile-related parameters are centralised here instead of being
hardcoded in models.py / rbf.py.  Pass an instance of ``TactileSimConfig``
to ``models`` to override defaults.

Usage
-----
    from utils.tactile_sim.config import TactileSimConfig, load_config

    # 1) Use defaults
    cfg = TactileSimConfig()

    # 2) Load from JSON
    cfg = load_config("path/to/tactile_config.json")

    # 3) Override individual fields
    cfg = TactileSimConfig(contact_threshold=0.006, force_threshold=0.001)

    # 4) Pass to models
    from utils.tactile_sim.models import models
    sim = models(..., tactile_config=cfg)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class TactileSimConfig:
    """Configurable parameters for the tactile simulation pipeline."""

    # --- Contact detection ---
    contact_threshold: float = 0.004
    penetration_threshold: float = 0.004

    # --- Force binarisation ---
    force_threshold: float = 5e-4

    # --- FSR processing ---
    fsr_force_threshold: float = 1e-4
    fsr_force_mode: str = "sum"

    # --- RBF kernel ---
    rbf_sigma: float = 0.005
    rbf_alpha: float = 320.0
    rbf_ell: float = 0.01

    # --- Force model ---
    k_n: float = 150.0
    k_d: float = 37.0
    k_t: float = 1.1
    mu: float = 1.3

    # --- Metadata (optional) ---
    description: str = ""

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str | Path, indent: int = 2) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=indent)

    @classmethod
    def from_dict(cls, d: dict) -> "TactileSimConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def load(cls, path: str | Path) -> "TactileSimConfig":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path) as f:
            raw = json.load(f)
        return cls.from_dict(raw)


def load_config(path: str | Path) -> TactileSimConfig:
    """Convenience alias for ``TactileSimConfig.load``."""
    return TactileSimConfig.load(path)
