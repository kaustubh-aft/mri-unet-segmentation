"""Verify all original Figshare v8 image/mask pairs and count unique patient IDs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from mri_seg.data import EXPECTED_PATIENTS, EXPECTED_SLICES, dataset_paths, load_slice


def verify(raw_dir: Path) -> None:
    slices = Counter()
    shapes = Counter()
    patients = defaultdict(set)
    empty_masks = 0
    for path in dataset_paths(raw_dir):
        record = load_slice(path)
        slices[record.tumor_type] += 1
        shapes[record.image.shape] += 1
        patients[record.patient_id].add(record.tumor_type)
        empty_masks += int(not record.mask.any())

    if slices != EXPECTED_SLICES or len(patients) != EXPECTED_PATIENTS:
        raise ValueError(f"Publisher counts differ: {dict(slices)} across {len(patients)} patient IDs")
    print(f"Verified {sum(slices.values())} image/mask pairs across {len(patients)} unique patient IDs.")
    for (height, width), count in sorted(shapes.items()):
        print(f"{height}×{width} original grid: {count} slices")
    print(f"Empty reference masks: {empty_masks}.")
    for tumor_type in EXPECTED_SLICES:
        count = sum(tumor_type in types for types in patients.values())
        print(f"{tumor_type}: {slices[tumor_type]} slices, {count} patient IDs")
    mixed = sum(len(types) > 1 for types in patients.values())
    print(f"Patient IDs associated with more than one tumor type: {mixed}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    try:
        verify(args.raw_dir)
    except ValueError as exc:
        parser.exit(1, f"Verification failed: {exc}\n")


if __name__ == "__main__":
    main()
