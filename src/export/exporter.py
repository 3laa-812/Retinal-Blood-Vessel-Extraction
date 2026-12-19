"""Export helpers for PNG masks/overlays, CSV/JSON metrics, and config JSON."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.pipeline.contracts import PipelineConfig, PipelineResult


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
    """Encode a boolean/binary mask as a lossless 0/255 PNG byte buffer."""
    u8 = (mask.astype(bool).astype(np.uint8)) * 255
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def image_to_png_bytes(image_rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 image as PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(image_rgb.astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def metrics_to_csv_bytes(per_image_metrics: list[dict[str, Any]]) -> bytes:
    """Serialize per-image metrics list to UTF-8 CSV bytes."""
    df = pd.DataFrame(per_image_metrics)
    return df.to_csv(index=False).encode("utf-8")


def metrics_to_json_bytes(eval_summary: dict[str, Any]) -> bytes:
    """Serialize evaluation summary dictionary to JSON bytes."""
    return json.dumps(eval_summary, indent=2, default=str).encode("utf-8")


def save_pipeline_exports(
    output_dir: str | Path,
    prefix: str,
    result: PipelineResult,
    config: PipelineConfig,
) -> dict[str, str]:
    """Save mask PNG, overlay PNG, and config JSON to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    mask_path = out / f"{prefix}_mask.png"
    overlay_path = out / f"{prefix}_overlay.png"
    config_path = out / f"{prefix}_config.json"

    mask_path.write_bytes(mask_to_png_bytes(result.final_mask))
    overlay_path.write_bytes(image_to_png_bytes(result.overlay))
    config_path.write_text(config.to_json(), encoding="utf-8")

    return {
        "mask_png": str(mask_path),
        "overlay_png": str(overlay_path),
        "config_json": str(config_path),
    }
