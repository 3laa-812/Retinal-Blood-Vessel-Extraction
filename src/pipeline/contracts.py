"""Data contracts for the classical retinal vessel extraction pipeline.

All shapes, dtypes, value ranges, channel orders, and mask encodings are
explicitly documented and enforced across module boundaries.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class DriveSample:
    """Represents a single retinal fundus sample (DRIVE or synthetic).

    Attributes:
        sample_id: Unique identifier (e.g., '21' for 21_training.tif).
        split: Dataset split ('training', 'validation', 'test', or 'synthetic').
        image_rgb: RGB uint8 image of shape (H, W, 3), range [0, 255].
        fov_mask: Optional boolean FOV mask of shape (H, W), True inside FOV.
        ground_truth: Optional boolean vessel mask of shape (H, W), True for vessel.
        metadata: Additional file paths or sample metadata.
    """

    sample_id: str
    split: str
    image_rgb: np.ndarray
    fov_mask: np.ndarray | None = None
    ground_truth: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    """Serializable configuration for the classical vessel extraction pipeline."""

    illumination_method: str = "none"
    illumination_params: dict[str, Any] = field(default_factory=dict)

    contrast_method: str = "clahe"
    contrast_params: dict[str, Any] = field(
        default_factory=lambda: {"clip_limit": 2.0, "tile_grid_size": [8, 8]}
    )

    denoise_method: str = "none"
    denoise_params: dict[str, Any] = field(default_factory=dict)

    enhancement_method: str = "frangi"
    enhancement_params: dict[str, Any] = field(
        default_factory=lambda: {"sigmas": [1.0, 2.0, 3.0], "black_ridges": True}
    )

    segmentation_method: str = "otsu"
    segmentation_params: dict[str, Any] = field(default_factory=dict)

    postprocess_params: dict[str, Any] = field(
        default_factory=lambda: {
            "min_size": 0,
            "closing_radius": 0,
            "opening_radius": 0,
        }
    )

    apply_fov_mask: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        """Create a PipelineConfig from a dictionary."""
        return cls(**data)

    def to_json(self, indent: int = 2) -> str:
        """Serialize configuration to a deterministic JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, raw_json: str) -> PipelineConfig:
        """Deserialize configuration from a JSON string."""
        return cls.from_dict(json.loads(raw_json))

    def cache_key(self) -> str:
        """Compute a deterministic SHA-256 hash for caching."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class PipelineResult:
    """Outputs and intermediate stage artifacts from running the inference pipeline.

    Note: Evaluation ground truth never enters PipelineResult or run_pipeline.
    """

    input_rgb: np.ndarray
    green: np.ndarray
    illuminated: np.ndarray
    preprocessed: np.ndarray
    response: np.ndarray
    raw_mask: np.ndarray
    final_mask: np.ndarray
    overlay: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
