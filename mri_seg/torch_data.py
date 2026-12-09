"""Load only the MRI slices assigned to a requested manifest partition."""

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from mri_seg.data import load_slice
from mri_seg.preprocess import preprocess_slice
from mri_seg.split import ManifestRow


class MRISlices(Dataset):
    def __init__(self, raw_dir: Path, rows: list[ManifestRow], split: str, include_patient_id: bool = False) -> None:
        self.raw_dir = raw_dir
        self.include_patient_id = include_patient_id
        self.rows = [row for row in rows if row.split == split]
        if not self.rows:
            raise ValueError(f"The manifest contains no slices for {split!r}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, str]:
        row = self.rows[index]
        record = load_slice(self.raw_dir / row.filename)
        if (record.patient_id, record.tumor_type, *record.image.shape) != (
            row.patient_id, row.tumor_type, row.original_height, row.original_width,
        ):
            raise ValueError(f"{row.filename}: manifest metadata does not match the MATLAB record")
        image, mask = preprocess_slice(record)
        tensors = torch.from_numpy(image).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0).float()
        if self.include_patient_id:
            return (*tensors, record.patient_id)
        return tensors
