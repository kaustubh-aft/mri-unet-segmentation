"""Audit a frozen Stage 4 checkpoint on the seed-43 validation cohort."""

import argparse
import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mri_seg.data import dataset_paths
from mri_seg.metrics import PatientDice
from mri_seg.model import UNet
from mri_seg.split import DEFAULT_MANIFEST, ManifestRow, read_manifest, validate_manifest
from mri_seg.torch_data import MRISlices


MANIFEST_HASH = "ddd46f8d8ba4e6721f0b9ba84fb48bd5d5bc9d76f5835874df5bcb59f743d2b0"
THRESHOLDS = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
BASELINE = 0.50
TOLERANCE = 0.0001
MAX_PRECISION_DROP = 0.05
OUTCOMES = ("empty_prediction", "nonempty_disjoint", "overlap")


@dataclass(frozen=True)
class SliceCounts:
    tp: np.ndarray
    fp: np.ndarray
    fn: np.ndarray
    outcome: np.ndarray


def audit_inputs(args, device):
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Missing full baseline selected.pt: {args.checkpoint}")
    manifest_bytes = args.manifest.read_bytes()
    checksum = sha256(manifest_bytes).hexdigest()
    if checksum != MANIFEST_HASH:
        raise ValueError("Expected the byte-identical seed-43 manifest")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if config.get("manifest_sha256") != checksum:
        raise ValueError("Checkpoint manifest SHA-256 differs from the validation manifest")
    expected_config = {
        "seed": 43, "training_patients": 164, "validation_patients": 35,
        "loss": "soft_dice", "selection_metric": "patient_macro_dice", "selection_threshold": BASELINE,
    }
    if (
        any(config.get(key) != value for key, value in expected_config.items())
        or config.get("pilot_train_batches", "missing") is not None
        or saved.get("threshold") != BASELINE
    ):
        raise ValueError("Expected the full Dice baseline checkpoint selected at threshold 0.5")
    epoch = int(saved["epoch"])
    archived_score = float(saved["validation_patient_macro_dice"])
    if not 1 <= epoch <= 30 or not 0 <= archived_score <= 1:
        raise ValueError("Invalid selected epoch or archived validation Dice")

    metrics = args.run_metrics or args.checkpoint.with_name("metrics.jsonl")
    provenance = "The selected checkpoint records its chosen epoch. The 30-epoch run log was unavailable."
    if metrics.is_file() or args.run_metrics is not None:
        history = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
        if [row["epoch"] for row in history] != list(range(1, 31)):
            raise ValueError("The supplied baseline log must cover epochs 1 through 30 exactly once")
        best = max(history, key=lambda row: row["validation"]["patient_macro_dice"])
        if best["epoch"] != epoch or not isclose(
            best["validation"]["patient_macro_dice"], archived_score, abs_tol=1e-7, rel_tol=0,
        ):
            raise ValueError("The baseline log disagrees with the selected epoch or archived score")
        provenance = "The baseline log confirms all 30 epochs and the archived best epoch."

    rows = read_manifest(args.manifest)
    validate_manifest(rows, dataset_paths(args.raw_dir))
    val = [row for row in rows if row.split == "validation"]
    val_ids = {row.patient_id for row in val}
    test = [row for row in rows if row.split == "test"]
    if len(val) != 472 or len(val_ids) != 35 or len({row.patient_id for row in test}) != 34:
        raise ValueError("Unexpected validation or held-out cohort size")
    if val_ids & {row.patient_id for row in test} or {row.filename for row in val} & {row.filename for row in test}:
        raise ValueError("Validation overlaps the held-out cohort")
    model = UNet()
    model.load_state_dict(saved["model_state"])
    return model.to(device).eval(), val, epoch, archived_score, provenance


@torch.inference_mode()
def predict_once(model, dataset, batch_size, device):
    images, references, probabilities = [], [], []
    seen = []
    for image, mask, patient_ids in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        logits = model(image.to(device)).cpu()
        if logits.shape != mask.shape or not torch.isfinite(logits).all():
            raise ValueError("Expected finite logits on the same grid as the reference")
        # Preserve Stage 4's hard decision logits >= 0 when caching probabilities.
        probability = logits.double().sigmoid()
        if not torch.equal(probability >= BASELINE, logits >= 0):
            raise ValueError("Numerical rounding changed a Stage 4 threshold decision")
        images.append(image[:, 0].numpy())
        references.append(mask[:, 0].numpy().astype(bool))
        probabilities.append(probability[:, 0].numpy())
        seen.extend(patient_ids)
    if seen != [row.patient_id for row in dataset.rows]:
        raise ValueError("Inference order or patient IDs differ from the validation manifest")
    result = tuple(np.concatenate(batches) for batches in (images, references, probabilities))
    if not result[1].any(axis=(1, 2)).all():
        raise ValueError("Expected a nonempty reference mask on every validation slice")
    return result


def slice_counts(reference, prediction):
    tp = (reference & prediction).sum(axis=(1, 2))
    predicted = prediction.sum(axis=(1, 2))
    actual = reference.sum(axis=(1, 2))
    outcome = np.where(predicted == 0, OUTCOMES[0], np.where(tp == 0, OUTCOMES[1], OUTCOMES[2]))
    return SliceCounts(tp, predicted - tp, actual - tp, outcome)


def summarize(counts, indices, patient_ids, scores, pixels_per_slice):
    tp = int(counts.tp[indices].sum())
    fp = int(counts.fp[indices].sum())
    fn = int(counts.fn[indices].sum())
    patients = {patient_ids[index] for index in indices}
    background = len(indices) * pixels_per_slice - tp - fn
    result = {
        "slices": len(indices), "patients": len(patients),
        "patient_macro_dice": fsum(scores[patient] for patient in sorted(patients)) / len(patients),
        "recall_micro": tp / (tp + fn),
        "precision_micro": tp / (tp + fp) if tp + fp else None,
        "tp_pixels": tp, "fp_pixels": fp, "fn_pixels": fn,
        "reference_pixels": tp + fn, "predicted_pixels": tp + fp, "background_pixels": background,
        "fp_fraction_background": fp / background if background else None,
    }
    for outcome in OUTCOMES:
        affected = indices[counts.outcome[indices] == outcome]
        result[f"{outcome}_slices"] = len(affected)
        result[f"{outcome}_patients"] = len({patient_ids[index] for index in affected})
        result[f"{outcome}_fp_pixels"] = int(counts.fp[affected].sum())
    misses = indices[counts.tp[indices] == 0]
    result["complete_miss_slices"] = len(misses)
    result["complete_miss_patients"] = len({patient_ids[index] for index in misses})
    return result


def sweep(rows: list[ManifestRow], reference, probabilities):
    patient_ids = [row.patient_id for row in rows]
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row.patient_id, []).append(index)
    pixels = int(np.prod(reference.shape[1:]))
    all_slices = np.arange(len(rows))
    sweep_rows, patient_rows, counts_at = [], [], {}
    baseline_scores = {}
    for threshold in THRESHOLDS:
        prediction = probabilities >= threshold
        metric = PatientDice()
        metric.update(torch.from_numpy(prediction), torch.from_numpy(reference), patient_ids)
        scores = metric.scores()
        counts = slice_counts(reference, prediction)
        counts_at[threshold] = counts
        sweep_rows.append({"threshold": threshold, **summarize(counts, all_slices, patient_ids, scores, pixels)})
        for patient, indices in sorted(groups.items()):
            summary = summarize(counts, np.array(indices), patient_ids, scores, pixels)
            summary["patient_dice"] = summary.pop("patient_macro_dice")
            patient_rows.append({
                "threshold": threshold, "patient_id": patient, "tumor_type": rows[indices[0]].tumor_type, **summary,
            })
        if threshold == BASELINE:
            baseline_scores = scores
    tumor_types = sorted({row.tumor_type for row in rows})
    type_rows = [
        {"tumor_type": kind, **summarize(
            counts_at[BASELINE], np.array([i for i, row in enumerate(rows) if row.tumor_type == kind]),
            patient_ids, baseline_scores, pixels,
        )}
        for kind in tumor_types
    ]
    return sweep_rows, patient_rows, type_rows, counts_at


def probability_stats(probability, reference):
    inside = probability[reference]
    outside = probability[~reference]
    return {
        "inside_mean": float(inside.mean()), "inside_p95": float(np.quantile(inside, 0.95)),
        "inside_max": float(inside.max()), "outside_mean": float(outside.mean()),
        "outside_p99": float(np.quantile(outside, 0.99)), "outside_max": float(outside.max()),
    }


def choose_examples(rows, baseline):
    choices = []
    used = set()
    for outcome in OUTCOMES:
        for glioma in (True, False):
            pool = [
                i for i, row in enumerate(rows)
                if (row.tumor_type == "glioma") == glioma and baseline.outcome[i] == outcome
            ]
            if not pool:
                continue
            distinct = [i for i in pool if rows[i].patient_id not in used]
            pool = distinct or pool
            if outcome == "overlap":
                pool.sort(key=lambda i: 2 * baseline.tp[i] / (2 * baseline.tp[i] + baseline.fp[i] + baseline.fn[i]))
            else:
                pool.sort(key=lambda i: baseline.fn[i])
            selected = pool[len(pool) // 2]
            used.add(rows[selected].patient_id)
            choices.append(selected)
    return choices


def save_plots(out, rows, images, masks, probabilities, summary, counts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    threshold = [row["threshold"] for row in summary]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for key, label in (("patient_macro_dice", "Patient-macro Dice"), ("recall_micro", "Pixel recall"),
                       ("precision_micro", "Pixel precision")):
        axes[0].plot(threshold, [row[key] if row[key] is not None else np.nan for row in summary],
                     marker="o", label=label)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend()
    for key, label in (("empty_prediction_slices", "Empty prediction"),
                       ("nonempty_disjoint_slices", "Nonempty, zero overlap")):
        axes[1].plot(threshold, [row[key] for row in summary], marker="o", label=label)
    axes[1].set_ylabel("Slices with complete misses")
    axes[1].legend()
    axes[2].plot(threshold, [row["fp_pixels"] for row in summary], marker="o", color="tab:red")
    axes[2].set_ylabel("False-positive pixels")
    for ax in axes:
        ax.set_xlabel("Threshold")
        ax.axvline(BASELINE, color="gray", linestyle="--", linewidth=1)
        ax.grid(alpha=0.25)
    fig.savefig(out / "threshold_sweep.png", dpi=160)
    plt.close(fig)

    examples = []
    for index in choose_examples(rows, counts):
        row = rows[index]
        prediction = probabilities[index] >= BASELINE
        fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), layout="constrained")
        panels = (images[index], masks[index], probabilities[index], prediction)
        titles = ("Model-grid MRI", "Reference mask", "Tumor probability", "Prediction at 0.50")
        for ax, image, title in zip(axes, panels, titles, strict=True):
            drawn = ax.imshow(image, cmap="magma" if title == "Tumor probability" else "gray", vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis("off")
            if title == "Tumor probability":
                fig.colorbar(drawn, ax=ax, fraction=0.046)
        category = str(counts.outcome[index])
        fig.suptitle(f"{row.filename} · {row.tumor_type} · {category.replace('_', ' ')}")
        filename = f"case_{Path(row.filename).stem}_{category}.png"
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)
        examples.append({
            "filename": row.filename, "tumor_type": row.tumor_type, "outcome": category,
            "plot": filename, **probability_stats(probabilities[index], masks[index]),
        })
    return examples


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def candidate_threshold(summary, baseline):
    minimum_precision = (baseline["precision_micro"] or 0.0) - MAX_PRECISION_DROP
    candidates = [
        row for row in summary if row["threshold"] != BASELINE
        and row["precision_micro"] is not None and row["precision_micro"] >= minimum_precision
        and row["patient_macro_dice"] >= baseline["patient_macro_dice"]
        and row["complete_miss_slices"] <= baseline["complete_miss_slices"]
        and (row["patient_macro_dice"] > baseline["patient_macro_dice"]
             or row["complete_miss_slices"] < baseline["complete_miss_slices"]
             or row["fp_pixels"] < baseline["fp_pixels"])
    ]
    return min(
        candidates, key=lambda row: (-row["patient_macro_dice"], row["complete_miss_slices"],
                                     row["fp_pixels"], abs(row["threshold"] - BASELINE)),
        default=None,
    )


def decimal(value):
    return "undefined" if value is None else f"{value:.6f}"


def write_report(out, epoch, archived, provenance, summary, types, misses, examples):
    baseline = next(row for row in summary if row["threshold"] == BASELINE)
    reproduced = isclose(baseline["patient_macro_dice"], archived, abs_tol=TOLERANCE, rel_tol=0)
    candidate = candidate_threshold(summary, baseline)
    lines = [
        "# Validation-only error audit", "",
        f"Baseline reproduction at threshold 0.50 **{'passed' if reproduced else 'did not pass'}**. "
        f"Selected epoch {epoch} had archived Dice **{archived:.6f}** and audit Dice "
        f"**{baseline['patient_macro_dice']:.6f}**. Absolute tolerance was {TOLERANCE:g}. {provenance}", "",
        f"The checkpoint and manifest SHA-256 matched. Inference covered {baseline['slices']} tumor-bearing "
        f"validation slices from {baseline['patients']} patients once on the 256×256 model grid. "
        "The inference dataset contained zero training or held-out test rows.", "",
        "Dice pools pixels across each patient's slices before averaging patients equally, including within tumor type. "
        "Recall and precision are micro-averaged across validation pixels as TP/(TP+FN) and TP/(TP+FP). "
        "Precision is undefined when the predicted foreground is empty across the cohort. "
        "False-positive pixels are predicted foreground outside the reference mask on tumor-bearing slices.", "",
        f"At 0.50, **{baseline['fp_pixels']:,} / {baseline['background_pixels']:,}** non-reference pixels "
        f"were marked foreground, with {baseline['predicted_pixels']:,} predicted and "
        f"{baseline['reference_pixels']:,} reference foreground pixels.", "",
        "| Slice outcome at 0.50 | Slices | Patients with ≥1 such slice | Outside-reference predicted pixels |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in zip(OUTCOMES, ("Empty prediction", "Nonempty with zero overlap", "Any overlap"), strict=True):
        lines.append(f"| {label} | {baseline[key + '_slices']} / {baseline['slices']} "
                     f"| {baseline[key + '_patients']} / {baseline['patients']} | {baseline[key + '_fp_pixels']:,} |")
    lines += [
        "", f"Either complete miss affected {baseline['complete_miss_patients']} / {baseline['patients']} patients. "
        "A patient can appear in more than one category.", "",
        "| Tumor type | Patients | Slices | Patient-macro Dice |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines += [f"| {row['tumor_type']} | {row['patients']} | {row['slices']} | {row['patient_macro_dice']:.6f} |"
              for row in types]
    lines += [
        "", "## Validation threshold selection", "",
        "| Threshold | Macro Dice | Pixel recall | Pixel precision | Empty | Disjoint | FP pixels |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {row['threshold']:.2f} | {row['patient_macro_dice']:.6f} | {row['recall_micro']:.6f} "
        f"| {decimal(row['precision_micro'])} | {row['empty_prediction_slices']} "
        f"| {row['nonempty_disjoint_slices']} | {row['fp_pixels']:,} |" for row in summary
    ]
    lower = min(summary, key=lambda row: row["threshold"])
    lines += [
        "", f"Moving from 0.50 to 0.20 changed complete misses from {baseline['complete_miss_slices']} "
        f"to {lower['complete_miss_slices']} and outside-reference predicted pixels from "
        f"{baseline['fp_pixels']:,} to {lower['fp_pixels']:,}. See [sweep plot](threshold_sweep.png).", "",
        "## Probability evidence", "",
    ]
    if misses:
        below = sum(row["inside_max"] >= THRESHOLDS[0] for row in misses)
        inside_peak = sum(row["inside_max"] > row["outside_max"] for row in misses)
        outside_peak = sum(row["outside_max"] > row["inside_max"] for row in misses)
        lines += [
            f"Among {len(misses)} baseline complete misses, {below} had at least one reference pixel at or above "
            f"{THRESHOLDS[0]:.2f} and below 0.50. This is threshold-recoverable overlap at that cutoff. "
            f"The peak was higher inside the reference on {inside_peak} slices, higher outside on "
            f"{outside_peak}, and tied on {len(misses) - inside_peak - outside_peak}.",
            "",
            "An inside peak below 0.50 supports a weak localized response. An outside peak supports a stronger "
            "response elsewhere, which can coexist with weak in-reference signal. Peak comparisons alone do not "
            "show that the detected region is anatomically meaningful or identify why the model missed the reference.", "",
        ]
    else:
        lines += ["There were zero complete misses at the baseline threshold.", ""]
    lines += [
        "Examples are deterministic, with glioma and other tumors represented where available. "
        "The heatmaps share a 0–1 scale.", "",
        "| Example | Tumor | Outcome | Inside mean / p95 / max | Outside mean / p99 / max |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for example in examples:
        inside = " / ".join(f"{example[key]:.3f}" for key in ("inside_mean", "inside_p95", "inside_max"))
        outside = " / ".join(f"{example[key]:.3f}" for key in ("outside_mean", "outside_p99", "outside_max"))
        lines.append(f"| [{example['filename']}]({example['plot']}) | {example['tumor_type']} "
                     f"| {example['outcome'].replace('_', ' ')} | {inside} | {outside} |")
    lines += [
        "", "## One next experiment", "",
        "The candidate rule requires no loss of macro Dice, no increase in complete misses, at most a 0.05 "
        "absolute pixel-precision drop, and an improvement in Dice, complete misses, or false-positive pixels. "
        "Eligible thresholds are ranked by Dice, then fewer misses, then fewer false-positive pixels.", "",
    ]
    if not reproduced:
        lines.append("**Reconcile baseline reproduction at 0.50** in the original training runtime using the "
                     "matching manifest, weights, and preprocessing. Defer threshold and loss decisions until its score matches.")
    elif candidate:
        lines.append(
            f"**Confirm the tradeoff at candidate threshold {candidate['threshold']:.2f}** with a paired "
            "patient bootstrap over the validation predictions, recording macro Dice, complete misses, and false-positive pixels. "
            f"The candidate gives Dice {candidate['patient_macro_dice']:.6f}, "
            f"{candidate['complete_miss_slices']} complete misses, and {candidate['fp_pixels']:,} false-positive pixels. "
            "Treat this as validation selection."
        )
        if candidate["complete_miss_slices"]:
            lines.append("A loss comparison could be informative if misses persist at the candidate threshold. "
                         "The probability maps alone cannot identify an effect of the training loss.")
    elif baseline["complete_miss_slices"]:
        lines.append("**Run a controlled Dice vs. Dice + binary cross-entropy comparison** with the same split, seeds, "
                     "architecture, optimizer, epoch budget, and 0.50 selection threshold. Compare validation patient-macro Dice, "
                     "complete misses, and false-positive pixels. Persistent misses make the comparison worth testing, "
                     "but this audit cannot attribute them to the loss.")
    else:
        lines.append("**Audit performance by reference area on validation**, using prespecified reference-size bins "
                     "and patient-level resampling to check whether small tumor regions have lower Dice.")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return reproduced


def produce_outputs(out, rows, images, reference, probabilities, epoch, archived, provenance):
    summary, patients, types, counts = sweep(rows, reference, probabilities)
    baseline_counts = counts[BASELINE]
    examples = save_plots(out, rows, images, reference, probabilities, summary, baseline_counts)
    misses = []
    for index in np.flatnonzero(baseline_counts.tp == 0):
        row = rows[index]
        misses.append({
            "filename": row.filename, "patient_id": row.patient_id, "tumor_type": row.tumor_type,
            "outcome": str(baseline_counts.outcome[index]),
            **probability_stats(probabilities[index], reference[index]),
        })
    write_csv(out / "threshold_sweep.csv", summary)
    write_csv(out / "per_patient.csv", patients)
    write_csv(out / "per_tumor_type_050.csv", types)
    if misses:
        write_csv(out / "miss_probabilities_050.csv", misses)
    return write_report(out, epoch, archived, provenance, summary, types, misses, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path)
    parser.add_argument("--raw-dir", default=Path("data/raw"), type=Path)
    parser.add_argument("--run-metrics", type=Path, help="30-epoch metrics.jsonl if kept elsewhere")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty audit output directory")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    try:
        model, rows, epoch, archived, provenance = audit_inputs(args, device)
        validation = MRISlices(args.raw_dir, rows, "validation", include_patient_id=True)
        print(f"Running one inference pass over {len(validation)} validation slices", flush=True)
        images, reference, probabilities = predict_once(model, validation, args.batch_size, device)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        reproduced = produce_outputs(args.output_dir, rows, images, reference, probabilities, epoch, archived, provenance)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Validation audit blocked: {error}\n")
    print(f"Baseline reproduction {'passed' if reproduced else 'did not pass'}. Report at {args.output_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
