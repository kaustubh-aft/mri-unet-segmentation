# Brain MRI tumor segmentation

[STAR case study](docs/STAR_CASE_STUDY.md)

The project requires no API keys or environment variables. Paths and training settings are supplied as command-line arguments. Keep any personal .env files and GitHub credentials local.

This educational project trains a four-level 2D U-Net from scratch on Jun Cheng’s contrast-enhanced MRI dataset. It predicts a binary tumor mask for a 256×256 input slice.

## Reproduce held-out evaluation

Use Python 3.12 with PyTorch 2.15.0, the dependencies in requirements-stage2.txt, and Matplotlib. The evaluator automatically uses CUDA if available or falls back to CPU.

```sh
python -m pip install -r requirements-stage2.txt matplotlib
python -m mri_seg.download
python -m mri_seg.split --seed 43
python evaluate.py selected.pt data/raw stage5
```

The evaluator checks the manifest hash against the checkpoint, uses the original patient split, and evaluates the frozen threshold. Pixel counts are pooled across each patient's slices, then each patient gets equal weight. The score is measured on the model's 256×256 grid. Contour images map predictions back to the original MRI grid. The fixed examples use three predetermined manifest positions and the failure examples show the three lowest slice Dice scores.

To train again, use a fresh run directory.

```sh
python -m mri_seg.train --device cuda --epochs 30 --batch-size 4 --run-dir baseline_30
```

## Viva notes

The encoder learns features at progressively smaller resolutions. The decoder upsamples them and uses skip connections to recover spatial details. Dice measures overlap between the predicted and reference masks. Soft Dice uses probabilities during training. The patient-level split keeps related slices from leaking between training and evaluation.

The test set represents held-out patients within the same dataset of tumor-bearing slices. The results describe this educational segmentation task.

Data attribution: Jun Cheng, brain tumor dataset, Figshare version 8, DOI 10.6084/m9.figshare.1512427.v8, CC BY 4.0. The original MRI archives are downloaded separately.

## Measured results

The 30-epoch run selected epoch 30 by validation Dice (0.7985). The frozen model scored 0.7896 mean per-patient Dice across 34 held-out patients and 439 slices. Evaluation writes test_metrics.json and per_patient.csv to the chosen output directory.
