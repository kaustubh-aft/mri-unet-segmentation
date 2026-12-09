"""Check full-dataset preprocessing and save alignment overlays from training."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mri_seg.data import SliceRecord, dataset_paths, load_slice
from mri_seg.preprocess import normalize_image, preprocess_slice
from mri_seg.split import DEFAULT_MANIFEST, read_manifest, validate_manifest


def overlay(image: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Draw the one-pixel inner boundary of the reference mask on the MRI."""
    foreground = np.asarray(mask, dtype=bool)
    padded = np.pad(foreground, 1)
    interior = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    contour = foreground & ~interior
    gray = np.rint(image * 255).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    rgb[contour] = (255, 84, 73)
    return Image.fromarray(rgb)


def save_overlay(
    output_dir: Path, filename: str, record: SliceRecord, image: np.ndarray, mask: np.ndarray,
) -> Path:
    height, width = record.image.shape
    before = overlay(normalize_image(record.image), record.mask)
    after = overlay(image, mask).resize(before.size, Image.Resampling.NEAREST)
    # Display the two panels at the same scale. The model arrays remain 256×256.
    canvas = Image.new("RGB", (width * 2 + 8, height + 44), "#19212c")
    canvas.paste(before, (0, 44))
    canvas.paste(after, (width + 8, 44))
    labels = ImageDraw.Draw(canvas)
    labels.text((7, 4), f"Training slice {filename} / {record.tumor_type}", fill="white")
    labels.text((7, 25), f"Original {width} x {height}", fill="white")
    displayed = " (shown 2x)" if width == 512 else ""
    labels.text((width + 15, 25), f"Preprocessed 256 x 256{displayed}", fill="white")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"train_alignment_{width}x{height}.png"
    canvas.save(path)
    return path


def verify(raw_dir: Path, manifest_path: Path, output_dir: Path) -> None:
    paths = dataset_paths(raw_dir)
    rows = read_manifest(manifest_path)
    validate_manifest(rows, paths)
    entries = {row.filename: row for row in rows}
    expected_overlays = {(256, 256), (512, 512)}
    examples = {}
    original_nonempty = Counter()
    became_empty = Counter()

    for path in paths:
        row = entries[path.name]
        record = load_slice(path)
        shape = record.image.shape
        if (row.patient_id, row.tumor_type, row.original_height, row.original_width) != (
            record.patient_id, record.tumor_type, *shape,
        ):
            raise ValueError(f"{path.name}: manifest metadata does not match the MATLAB record")

        image, mask = preprocess_slice(record)
        if image.shape != (256, 256) or mask.shape != image.shape:
            raise ValueError(f"{path.name}: preprocessed image and mask must both be 256×256")
        if image.dtype != np.float32 or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError(f"{path.name}: expected finite float32 MRI intensities in [0, 1]")
        if mask.dtype != np.uint8 or not ((mask == 0) | (mask == 1)).all():
            raise ValueError(f"{path.name}: resized mask is not binary uint8")
        if shape == mask.shape and not np.array_equal(record.mask, mask):
            raise ValueError(f"{path.name}: resizing changed a mask that was already 256×256")
        if record.mask.any():
            original_nonempty[shape] += 1
            became_empty[shape] += int(not mask.any())

        if row.split == "train" and shape in expected_overlays and shape not in examples:
            examples[shape] = (path.name, record, image, mask)

    if set(examples) != expected_overlays:
        raise ValueError("Training manifest needs a slice from each native grid for the overlays")

    print(f"Checked {len(rows)} real preprocessed pairs. All images are finite float32 in [0, 1] and masks are binary.")
    for (height, width), count in sorted(original_nonempty.items()):
        print(f"{height}×{width}: {became_empty[(height, width)]} of {count} nonempty masks became empty.")
    print(f"Total: {sum(became_empty.values())} of {sum(original_nonempty.values())} nonempty masks became empty.")
    for _, example in sorted(examples.items()):
        output = save_overlay(output_dir, *example)
        print(f"Saved {output} from training slice {example[0]}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--overlay-dir", type=Path, default=Path("outputs/stage2"))
    args = parser.parse_args()
    try:
        verify(args.raw_dir, args.manifest, args.overlay_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Preprocessing check failed: {exc}\n")


if __name__ == "__main__":
    main()
