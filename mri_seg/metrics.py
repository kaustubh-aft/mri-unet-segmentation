"""Soft Dice loss and thresholded Dice for binary segmentation."""

from collections import Counter
from math import fsum

import torch
from torch import Tensor


def soft_dice_loss(logits: Tensor, target: Tensor) -> Tensor:
    probabilities = logits.sigmoid().flatten(start_dim=1)
    reference = target.flatten(start_dim=1)
    intersection = (probabilities * reference).sum(dim=1)
    denominator = probabilities.sum(dim=1) + reference.sum(dim=1)
    smooth = 1e-6
    dice = (2 * intersection + smooth) / (denominator + smooth)
    return 1 - dice.mean()


def binary_dice(prediction: Tensor, target: Tensor) -> Tensor:
    """Return one exact Dice score per slice. Both empty scores 1."""
    prediction = prediction.bool().flatten(start_dim=1)
    target = target.bool().flatten(start_dim=1)
    intersection = (prediction & target).sum(dim=1)
    denominator = prediction.sum(dim=1) + target.sum(dim=1)
    return torch.where(denominator == 0, 1.0, 2 * intersection / denominator.clamp_min(1))


class PatientDice:
    """Pool per-slice pixel counts within each patient before computing Dice."""

    def __init__(self) -> None:
        self.intersections: Counter[str] = Counter()
        self.areas: Counter[str] = Counter()

    def update(self, prediction: Tensor, target: Tensor, patient_ids: list[str]) -> None:
        pred = prediction.bool().flatten(start_dim=1)
        ref = target.bool().flatten(start_dim=1)
        counts = torch.stack(((pred & ref).sum(1), pred.sum(1) + ref.sum(1)), dim=1).cpu().tolist()
        for patient_id, (intersection, area) in zip(patient_ids, counts, strict=True):
            self.intersections[patient_id] += intersection
            self.areas[patient_id] += area

    def scores(self) -> dict[str, float]:
        return {
            patient_id: 2 * self.intersections[patient_id] / area if area else 1.0
            for patient_id, area in self.areas.items()
        }

    def mean(self) -> float:
        scores = self.scores()
        if not scores:
            raise ValueError("Patient-macro Dice requires patient IDs")
        return fsum(scores.values()) / len(scores)
