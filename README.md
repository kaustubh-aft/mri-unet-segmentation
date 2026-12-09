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

## Reproduce training in Colab

Open the [reproducible Colab notebook](notebooks/Stage_4_Colab_Reproducible.ipynb) in a GPU runtime. The notebook checks out the pinned project revision and verifies the seed-43 patient manifest before running a two-batch GPU pilot and the separate 30-epoch baseline. [Open in Colab](https://colab.research.google.com/github/kaustubh-aft/mri-unet-segmentation/blob/main/notebooks/Stage_4_Colab_Reproducible.ipynb)

By default, the notebook saves archives and checkpoints under `MyDrive/mri_unet_stage4/`. Rerun the training cell to resume from existing checkpoints. The full run's selected checkpoint and epoch metrics are written to `baseline_30/selected.pt` and `baseline_30/metrics.jsonl` within that folder. Set `USE_DRIVE = False` to use temporary runtime storage.

To train locally with CUDA, use a fresh run directory.

```sh
python -m mri_seg.train --device cuda --epochs 30 --batch-size 4 --run-dir baseline_30
```

## Viva notes

The encoder learns features at progressively smaller resolutions. The decoder upsamples them and uses skip connections to recover spatial details. Dice measures overlap between the predicted and reference masks. Soft Dice uses probabilities during training. The patient-level split keeps related slices from leaking between training and evaluation.

The test set represents held-out patients within the same dataset of tumor-bearing slices. The results describe this educational segmentation task.

Data attribution: Jun Cheng, brain tumor dataset, Figshare version 8, DOI 10.6084/m9.figshare.1512427.v8, CC BY 4.0. The original MRI archives are downloaded separately.

## Measured results

The 30-epoch run selected epoch 30 by validation Dice (0.7985). The frozen model scored 0.7896 mean per-patient Dice across 34 held-out patients and 439 slices. Evaluation writes test_metrics.json and per_patient.csv to the chosen output directory.
