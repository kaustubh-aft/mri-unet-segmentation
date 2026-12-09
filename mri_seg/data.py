"""Read one Jun Cheng MATLAB v7.3 MRI slice and its reference mask."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from numpy.typing import NDArray


TUMOR_TYPES = {1: "meningioma", 2: "glioma", 3: "pituitary tumor"}
EXPECTED_SLICES = {"meningioma": 708, "glioma": 1426, "pituitary tumor": 930}
EXPECTED_PATIENTS = 233


def dataset_paths(raw_dir: Path) -> list[Path]:
    """Return the complete v8 catalog in slice-number order."""
    paths = [raw_dir / f"{index}.mat" for index in range(1, sum(EXPECTED_SLICES.values()) + 1)]
    expected = {path.name for path in paths}
    actual = {path.name for path in raw_dir.glob("*.mat") if path.is_file()}
    if actual != expected:
        raise ValueError(
            f"{raw_dir}: expected the four v8 archives. "
            f"Missing {len(expected - actual)} records and found {len(actual - expected)} unexpected records."
        )
    return paths


@dataclass(frozen=True)
class SliceRecord:
    image: NDArray[np.int16]
    mask: NDArray[np.bool_]
    patient_id: str
    tumor_type: str


def load_slice(path: str | Path) -> SliceRecord:
    """Return a grayscale image and boolean mask in original row/column order."""
    try:
        with h5py.File(path, "r") as mat_file:
            data = mat_file["cjdata"]
            # MATLAB v7.3 stores matrices in reversed axis order in HDF5.
            image = data["image"][()].T
            raw_mask = data["tumorMask"][()].T
            # PID is a MATLAB char vector. Preserve letters and leading zeros.
            pid_codes = data["PID"][()].ravel().astype("<u2")
            patient_id = pid_codes.tobytes().decode("utf-16-le").rstrip("\x00").strip()
            label = data["label"][()].item()
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read a Cheng MATLAB v7.3 record: {exc}") from exc

    if image.ndim != 2 or image.size == 0 or raw_mask.shape != image.shape or image.dtype != np.int16:
        raise ValueError(f"{path}: expected a nonempty int16 grayscale image and a mask on the same grid")
    if not ((raw_mask == 0) | (raw_mask == 1)).all():
        raise ValueError(f"{path}: mask contains values outside 0 and 1")
    if not patient_id or "\x00" in patient_id:
        raise ValueError(f"{path}: missing or malformed patient ID")
    if label not in TUMOR_TYPES:
        raise ValueError(f"{path}: unknown tumor label {label}")

    return SliceRecord(image, raw_mask.astype(np.bool_), patient_id, TUMOR_TYPES[label])
