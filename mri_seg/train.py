"""Train the Dice baseline using the manifest's train and validation partitions."""

import argparse
import json
from dataclasses import asdict, dataclass
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from mri_seg.data import dataset_paths
from mri_seg.metrics import PatientDice, binary_dice, soft_dice_loss
from mri_seg.model import UNet
from mri_seg.split import DEFAULT_MANIFEST, DEFAULT_SEED, read_manifest, validate_manifest
from mri_seg.torch_data import MRISlices


SELECTION_THRESHOLD = 0.5


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    dice: float
    slices: int
    patient_macro_dice: float | None
    patients: int


def run_epoch(
    model: UNet, batches: DataLoader, device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> EpochMetrics:
    training = optimizer is not None
    model.train(training)
    total_loss = total_dice = 0.0
    slices = 0
    patient_dice = PatientDice()
    with torch.set_grad_enabled(training):
        for images, masks, *metadata in islice(batches, max_batches):
            images, masks = images.to(device), masks.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = soft_dice_loss(logits, masks)
            if not torch.isfinite(loss):
                raise RuntimeError("Soft Dice loss is not finite")
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            prediction = logits.detach() >= 0  # sigmoid(logit) >= 0.5
            total_dice += binary_dice(prediction, masks).sum().item()
            if metadata:
                patient_dice.update(prediction, masks, metadata[0])
            slices += batch_size
    if slices == 0:
        raise ValueError("Epoch received no slices")
    patients = len(patient_dice.areas)
    return EpochMetrics(
        total_loss / slices, total_dice / slices, slices,
        patient_dice.mean() if patients else None, patients,
    )


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_log(path: Path, entries: list[dict]) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as target:
            for entry in entries:
                target.write(json.dumps(entry, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fit(
    train_batches: DataLoader, validation_batches: DataLoader | None, run_dir: Path,
    device: torch.device, epochs: int, config: dict, resume: bool = False,
) -> None:
    latest = run_dir / "last.pt"
    best = run_dir / "best-validation.pt"
    paths = [path for path in (latest, best) if path.exists()]
    if resume != bool(paths):
        raise ValueError("Use --resume for an existing run or choose a new run directory")

    patient_selection = config.get("selection_metric") == "patient_macro_dice"
    torch.manual_seed(config["seed"])
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    last_epoch = 0
    best_score = float("-inf")
    history = []
    if resume:
        # If interrupted between writes, the best checkpoint can be newer than last.pt.
        states = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
        state = max(states, key=lambda saved: saved["epoch"])
        if state["config"] != config:
            raise ValueError("Run settings or manifest differ from the checkpoint")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        last_epoch = state["epoch"]
        best_score = state["best_selection_score"] if "best_selection_score" in state else -state["best_validation_loss"]
        history = state.get("history", [])
        del states, state
        print(f"Resumed after epoch {last_epoch}", flush=True)
    if epochs < last_epoch:
        raise ValueError(f"Requested {epochs} total epochs but the checkpoint already completed {last_epoch}")

    run_dir.mkdir(parents=True, exist_ok=True)
    write_log(run_dir / "config.json", [{
        **config, "requested_epochs": epochs, "device": str(device),
        "threads": torch.get_num_threads(), "torch_version": str(torch.__version__),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }])
    if history:
        write_log(run_dir / "metrics.jsonl", history)

    for epoch in range(last_epoch + 1, epochs + 1):
        # Recreate the shuffle for this epoch even in a fresh resume process.
        train_batches.generator.manual_seed(config["seed"] + epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        train = run_epoch(model, train_batches, device, optimizer, config.get("pilot_train_batches"))
        validation = run_epoch(model, validation_batches, device) if validation_batches is not None else None
        score = None
        if validation is not None:
            if patient_selection and validation.patients != config["validation_patients"]:
                raise ValueError(f"Expected {config['validation_patients']} validation patients, got {validation.patients}")
            score = validation.patient_macro_dice if patient_selection else -validation.loss
        improved = score is not None and score > best_score
        if improved:
            best_score = score
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record = {
            "epoch": epoch, "train": asdict(train),
            "validation": asdict(validation) if validation is not None else None,
            "compute_seconds": perf_counter() - started,
            "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else None,
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else None,
            "new_best": improved,
        }
        history.append(record)
        state = {
            "epoch": epoch, "config": config,
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "best_selection_score": best_score, "history": history,
            "validation_loss": validation.loss if validation is not None else None,
        }
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(latest, state)
        write_log(run_dir / "metrics.jsonl", history)
        message = f"epoch {epoch:03d} train loss {train.loss:.6f} slice Dice {train.dice:.6f}"
        if validation is not None:
            message += f" | validation loss {validation.loss:.6f} slice Dice {validation.dice:.6f}"
        if patient_selection:
            message += f" | validation patient-macro Dice {validation.patient_macro_dice:.6f} ({validation.patients} patients)"
        message += f" | compute {record['compute_seconds']:.1f}s"
        if device.type == "cuda":
            message += f" | CUDA peak {record['cuda_peak_allocated_mib']:.0f} MiB allocated"
        print(message, flush=True)

    if patient_selection:
        selected = torch.load(best, map_location="cpu", weights_only=True)
        save_checkpoint(run_dir / "selected.pt", {
            "epoch": selected["epoch"], "config": selected["config"],
            "model_state": selected["model_state"], "threshold": SELECTION_THRESHOLD,
            "validation_patient_macro_dice": selected["best_selection_score"],
        })
        print(
            f"Selected epoch {selected['epoch']} at threshold {SELECTION_THRESHOLD:.2f}. "
            f"Validation patient-macro Dice {selected['best_selection_score']:.6f}. "
            f"Saved {run_dir / 'selected.pt'}.", flush=True,
        )


def training_loader(dataset, batch_size: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1, help="Total epochs, including any already completed")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
    parser.add_argument("--pilot-train-batches", type=int, help="Cap training batches per epoch for a separate pilot run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("Epochs, batch size, threads, and learning rate must be positive and finite")
    if args.pilot_train_batches is not None and args.pilot_train_batches < 1:
        parser.error("--pilot-train-batches must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the installed PyTorch environment")

    torch.set_num_threads(args.threads)
    try:
        rows = read_manifest(args.manifest)
        validate_manifest(rows, dataset_paths(args.raw_dir))
        train = MRISlices(args.raw_dir, rows, "train")
        validation = MRISlices(args.raw_dir, rows, "validation", include_patient_id=True)
        train_batches = training_loader(train, args.batch_size)
        validation_batches = DataLoader(validation, batch_size=args.batch_size)
        with args.manifest.open("rb") as source:
            manifest_hash = file_digest(source, "sha256").hexdigest()
        config = {
            "manifest_sha256": manifest_hash, "seed": args.seed,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "loss": "soft_dice", "optimizer": "adam",
            "selection_metric": "patient_macro_dice", "selection_threshold": SELECTION_THRESHOLD,
            "pilot_train_batches": args.pilot_train_batches,
            "training_patients": len({row.patient_id for row in train.rows}),
            "validation_patients": len({row.patient_id for row in validation.rows}),
        }
        fit(train_batches, validation_batches, args.run_dir, torch.device(args.device), args.epochs, config, args.resume)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
