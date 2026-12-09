from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from mri_seg.metrics import PatientDice
from mri_seg.split import ManifestRow, validate_manifest


class ManifestTests(TestCase):
    @patch("mri_seg.split.EXPECTED_PATIENTS", 2)
    @patch("mri_seg.split.EXPECTED_SLICES", {"glioma": 3})
    def test_rejects_patient_in_train_and_test(self):
        rows = [
            ManifestRow("1.mat", "A", "glioma", "train", 256, 256),
            ManifestRow("2.mat", "A", "glioma", "train", 256, 256),
            ManifestRow("3.mat", "B", "glioma", "test", 256, 256),
        ]
        paths = [Path(row.filename) for row in rows]
        validate_manifest(rows, paths)
        rows[1] = replace(rows[1], split="test")
        with self.assertRaisesRegex(ValueError, "Patient leakage"):
            validate_manifest(rows, paths)


class PatientDiceTests(TestCase):
    def test_pools_pixels_within_patient_then_weights_patients_equally(self):
        metric = PatientDice()
        # Patient A hits a two-pixel lesion and misses a four-pixel lesion.
        metric.update(torch.tensor([[1, 1, 0, 0]]), torch.tensor([[1, 1, 0, 0]]), ["A"])
        metric.update(
            torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]]),
            torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]]),
            ["A", "B"],
        )
        self.assertEqual(metric.scores(), {"A": 0.5, "B": 1.0})
        self.assertEqual(metric.mean(), 0.75)  # Slice-macro Dice would be 2/3.
