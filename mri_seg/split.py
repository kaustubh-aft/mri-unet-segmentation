"""Build a reproducible, tumor-stratified patient split for Figshare v8."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from mri_seg.data import EXPECTED_PATIENTS, EXPECTED_SLICES, dataset_paths, load_slice


DEFAULT_SEED = 43
DEFAULT_MANIFEST = Path("data/manifests/patient_split.csv")
SPLIT_PERCENT = {"train": 70, "validation": 15, "test": 15}
COLUMNS = ["filename", "patient_id", "tumor_type", "split", "original_height", "original_width"]


@dataclass(frozen=True)
class ManifestRow:
    filename: str
    patient_id: str
    tumor_type: str
    split: str
    original_height: int
    original_width: int


def assign_patients(patient_types: dict[str, str], seed: int) -> dict[str, str]:
    rng = Random(seed)
    assignments = {}
    for tumor_type in EXPECTED_SLICES:
        patients = sorted(pid for pid, kind in patient_types.items() if kind == tumor_type)
        rng.shuffle(patients)
        quotas = {split: len(patients) * percent for split, percent in SPLIT_PERCENT.items()}
        counts = {split: quota // 100 for split, quota in quotas.items()}
        # Allocate leftover patients by largest fractional remainder.
        remainder_order = sorted(quotas, key=lambda split: quotas[split] % 100, reverse=True)
        for split in remainder_order[:len(patients) - sum(counts.values())]:
            counts[split] += 1

        start = 0
        for split, count in counts.items():
            for patient_id in patients[start:start + count]:
                assignments[patient_id] = split
            start += count
    return assignments


def build_manifest(paths: list[Path], seed: int) -> list[ManifestRow]:
    catalog = []
    patient_types = {}
    for path in paths:
        record = load_slice(path)
        if patient_types.setdefault(record.patient_id, record.tumor_type) != record.tumor_type:
            raise ValueError(f"{path.name}: patient has conflicting tumor types")
        catalog.append((path.name, record.patient_id, record.tumor_type, record.image.shape))

    assignments = assign_patients(patient_types, seed)
    return [
        ManifestRow(name, patient_id, tumor_type, assignments[patient_id], height, width)
        for name, patient_id, tumor_type, (height, width) in catalog
    ]


def validate_manifest(rows: list[ManifestRow], paths: list[Path]) -> None:
    expected = Counter(path.name for path in paths)
    actual = Counter(row.filename for row in rows)
    if actual != expected:
        raise ValueError(
            f"Manifest coverage failed: {sum((expected - actual).values())} missing rows and "
            f"{sum((actual - expected).values())} duplicate or unexpected rows"
        )

    patient_splits = defaultdict(set)
    for row in rows:
        if row.split not in SPLIT_PERCENT:
            raise ValueError(f"{row.filename}: unknown split {row.split!r}")
        if not row.patient_id or min(row.original_height, row.original_width) < 1:
            raise ValueError(f"{row.filename}: missing patient ID or invalid original grid")
        patient_splits[row.patient_id].add(row.split)

    counts = Counter(row.tumor_type for row in rows)
    if len(patient_splits) != EXPECTED_PATIENTS or counts != EXPECTED_SLICES:
        raise ValueError(f"Manifest totals differ from Figshare v8: {len(patient_splits)} patients, {dict(counts)}")
    overlap = sum(len(splits) > 1 for splits in patient_splits.values())
    if overlap:
        raise ValueError(f"Patient leakage: {overlap} patients appear in multiple splits")


def read_manifest(path: Path) -> list[ManifestRow]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: unexpected manifest columns")
        return [
            ManifestRow(
                row["filename"], row["patient_id"], row["tumor_type"], row["split"],
                int(row["original_height"]), int(row["original_width"]),
            )
            for row in reader
        ]


def write_manifest(rows: list[ManifestRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def print_counts(rows: list[ManifestRow]) -> None:
    print(f"{'Split':<12} {'Tumor type':<16} {'Patients':>8} {'Slices':>8}")
    for split in SPLIT_PERCENT:
        members = [row for row in rows if row.split == split]
        for tumor_type in (*EXPECTED_SLICES, "Total"):
            subset = members if tumor_type == "Total" else [row for row in members if row.tumor_type == tumor_type]
            patients = {row.patient_id for row in subset}
            print(f"{split:<12} {tumor_type:<16} {len(patients):>8} {len(subset):>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        paths = dataset_paths(args.raw_dir)
        rows = build_manifest(paths, args.seed)
        validate_manifest(rows, paths)
        write_manifest(rows, args.manifest)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Split failed: {exc}\n")
    print(f"Seed {args.seed}. Wrote {args.manifest}. Verified {len(rows)} unique slices and zero patient overlap.")
    print_counts(rows)


if __name__ == "__main__":
    main()
