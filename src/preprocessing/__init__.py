"""Preprocessing modules: green channel, illumination correction, contrast, denoising."""

from src.preprocessing.contrast import enhance_contrast
from src.preprocessing.denoising import denoise_image
from src.preprocessing.green_channel import extract_green_channel
from src.preprocessing.illumination import correct_illumination

__all__ = [
    "extract_green_channel",
    "correct_illumination",
    "enhance_contrast",
    "denoise_image",
]
