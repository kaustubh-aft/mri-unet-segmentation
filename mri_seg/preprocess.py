"""Prepare one aligned MRI and tumor mask for the 256×256 model grid."""

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from mri_seg.data import SliceRecord


MODEL_SIZE = (256, 256)


def normalize_image(image: NDArray[np.int16]) -> NDArray[np.float32]:
    """Min-max normalize one whole slice. A constant slice becomes all zeros."""
    normalized = image.astype(np.float32)
    normalized -= normalized.min()
    span = normalized.max()
    if span > 0:
        normalized /= span
    return normalized


def preprocess_slice(record: SliceRecord) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Return 2D arrays with image intensities in [0, 1] and mask values in {0, 1}."""
    image = normalize_image(record.image)
    mask = record.mask.astype(np.uint8)
    # Both resamplers map pixel centers between the same input and output grids.
    image = Image.fromarray(image).resize(MODEL_SIZE, Image.Resampling.BILINEAR)
    mask = Image.fromarray(mask).resize(MODEL_SIZE, Image.Resampling.NEAREST)
    return np.array(image), np.array(mask)
