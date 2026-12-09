"""Run Stage 3 checks without loading real validation or test images."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from mri_seg.data import dataset_paths
from mri_seg.metrics import binary_dice, soft_dice_loss
from mri_seg.model import UNet
from mri_seg.split import DEFAULT_MANIFEST, DEFAULT_SEED, read_manifest, validate_manifest
from mri_seg.torch_data import MRISlices
from mri_seg.train import fit, run_epoch, training_loader


CPU = torch.device("cpu")
TINY_FILES = ("1.mat", "955.mat")


def check_synthetic(run_dir: Path) -> None:
    torch.manual_seed(DEFAULT_SEED)
    images = torch.rand(2, 1, 256, 256)
    with torch.no_grad():
        logits = UNet()(images)
    assert logits.shape == (2, 1, 256, 256) and torch.isfinite(logits).all()
    print(f"Synthetic forward shape {list(logits.shape)}", flush=True)

    prediction = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
    target = torch.tensor([[1, 1, 0, 0]] * 3 + [[0, 0, 0, 0]] * 2)
    expected = torch.tensor([1.0, 0.0, 0.5, 1.0, 0.0])
    torch.testing.assert_close(binary_dice(prediction, target), expected)
    soft_scores = [1 - soft_dice_loss(case, target[:1]).item() for case in (
        (2 * prediction[:1] - 1).float() * 30,
        (2 * prediction[1:2] - 1).float() * 30,
        torch.zeros_like(target[:1], dtype=torch.float32),
    )]
    torch.testing.assert_close(torch.tensor(soft_scores), torch.tensor([1.0, 0.0, 0.5]), atol=1e-6, rtol=0)
    print(f"Synthetic hard Dice {expected.tolist()}; soft Dice {soft_scores}", flush=True)

    masks = torch.zeros_like(images)
    masks[:, :, 64:192, 64:192] = 1
    training = training_loader(TensorDataset(images[:1], masks[:1]), 1)
    validation = DataLoader(TensorDataset(images[1:], masks[1:]), batch_size=1)
    settings = {"seed": DEFAULT_SEED, "learning_rate": 1e-3, "batch_size": 1, "check": "synthetic"}
    fit(training, validation, run_dir, CPU, 1, settings)
    first = torch.load(run_dir / "last.pt", weights_only=True)
    assert first["epoch"] == 1
    assert all(moment["step"].item() == 1 for moment in first["optimizer_state"]["state"].values())

    fit(training, validation, run_dir, CPU, 2, settings, resume=True)
    final = torch.load(run_dir / "last.pt", weights_only=True)
    best = torch.load(run_dir / "best-validation.pt", weights_only=True)
    assert final["epoch"] == 2
    assert all(moment["step"].item() == 2 for moment in final["optimizer_state"]["state"].values())
    assert not torch.equal(first["model_state"]["head.weight"], final["model_state"]["head.weight"])
    assert best["validation_loss"] == min(first["validation_loss"], final["validation_loss"])
    with TemporaryDirectory() as directory:
        uninterrupted = Path(directory)
        fit(training, validation, uninterrupted, CPU, 2, settings)
        expected = torch.load(uninterrupted / "last.pt", weights_only=True)
        for name, weight in expected["model_state"].items():
            torch.testing.assert_close(final["model_state"][name], weight, rtol=0, atol=0)
    print("Synthetic CPU step, best-validation checkpoint, and resumed optimizer state verified.", flush=True)


def check_real(args: argparse.Namespace) -> None:
    rows = read_manifest(args.manifest)
    validate_manifest(rows, dataset_paths(args.raw_dir))
    training = MRISlices(args.raw_dir, rows, "train")
    indices = {row.filename: index for index, row in enumerate(training.rows)}
    if not all(name in indices for name in TINY_FILES):
        raise ValueError("Both fixed smoke-test slices must belong to training patients")
    examples = [training[indices[name]] for name in TINY_FILES]
    patients = {training.rows[indices[name]].patient_id for name in TINY_FILES}
    assert len(patients) == len(TINY_FILES)
    images, masks = (torch.stack(items) for items in zip(*examples))
    tiny = TensorDataset(images, masks)
    scoring = DataLoader(tiny, batch_size=len(tiny))
    repeat_indices = list(range(len(tiny))) * args.steps_per_epoch
    repeated = DataLoader(
        Subset(tiny, repeat_indices), batch_size=len(tiny), generator=torch.Generator(),
    )
    settings = {
        "seed": DEFAULT_SEED, "learning_rate": args.learning_rate,
        "batch_size": len(tiny), "check": "real training subset",
        "filenames": TINY_FILES, "steps_per_epoch": args.steps_per_epoch,
    }
    torch.manual_seed(DEFAULT_SEED)
    model = UNet()
    initial = run_epoch(model, scoring, CPU)
    print(f"Real training-only {TINY_FILES}: initial loss {initial.loss:.6f} Dice {initial.dice:.6f}", flush=True)
    fit(repeated, None, args.run_dir, CPU, args.epochs, settings, resume=args.resume)
    final = torch.load(args.run_dir / "last.pt", weights_only=True)
    model.load_state_dict(final["model_state"])
    result = run_epoch(model, scoring, CPU)
    print(f"Real training-only after {final['epoch'] * args.steps_per_epoch} steps:"
          f" loss {result.loss:.6f} Dice {result.dice:.6f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("synthetic", "real"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.steps_per_epoch, args.threads) < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("Epochs, steps, threads, and learning rate must be positive and finite")
    if args.resume and args.check == "synthetic":
        parser.error("The synthetic check exercises resume itself. Use a new run directory.")
    torch.set_num_threads(args.threads)
    if args.check == "synthetic":
        check_synthetic(args.run_dir)
    else:
        check_real(args)


if __name__ == "__main__":
    main()
