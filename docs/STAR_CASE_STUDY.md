# Brain tumor segmentation with a 2D U-Net

## Situation
I wanted to learn how a segmentation model outlines tumors on MRI slices and how to measure performance on patients it had never seen. Jun Cheng’s Figshare dataset contains 3,064 contrast-enhanced MRI slices from 233 patients. Slices from the same patient can be similar, so I grouped them by patient before splitting.

## Task
Train a 2D U-Net from randomly initialized weights and evaluate its tumor masks. Use mean per-patient Dice as the headline metric and track complete misses separately.

## Action
I worked with Codex to implement and verify the pipeline, then ran full training in Google Colab. The pipeline normalized images, resized images and binary masks to 256 × 256, and used a seed-43 split of 164 training, 35 validation, and 34 test patients with zero overlap. I trained a four-level PyTorch U-Net with soft Dice loss for 30 epochs. Checkpoint selection used validation patient-macro Dice at a fixed threshold of 0.50. The final evaluation pooled pixel counts within each patient and gave each patient equal weight.

## Result
The selected model achieved **0.7896 mean Dice on 34 held-out patients across 439 slices**. Dice by tumor type was 0.6756 for glioma, 0.9101 for meningioma, and 0.7937 for pituitary tumor.

The validation audit reproduced **0.798545 Dice** and found **11 complete misses across 472 validation slices**. In all 11, the model produced a mask with zero overlap with the reference. Increasing the threshold to 0.80 reduced false-positive pixels from 143,029 to 136,622 while leaving the miss count at 11. These measurements describe tumor-bearing slices from the same dataset.

## Next experiment
Compare soft Dice with soft Dice plus binary cross-entropy under the same patient split, architecture, 30-epoch budget, and 0.50 threshold. Compare complete misses and patient-level Dice on validation patients. This experiment is planned.

Dataset: Jun Cheng, Figshare v8, DOI 10.6084/m9.figshare.1512427.v8, CC BY 4.0.
