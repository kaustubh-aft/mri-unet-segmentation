import csv
import json
import sys
from collections import defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import DataLoader

from mri_seg.data import dataset_paths, load_slice
from mri_seg.metrics import PatientDice, binary_dice
from mri_seg.model import UNet
from mri_seg.split import DEFAULT_MANIFEST, read_manifest, validate_manifest
from mri_seg.torch_data import MRISlices

checkpoint, raw, out = map(Path, sys.argv[1:])
state = torch.load(checkpoint, map_location='cpu', weights_only=True)
if sha256(DEFAULT_MANIFEST.read_bytes()).hexdigest() != state['config']['manifest_sha256']:
    raise SystemExit("Checkpoint manifest SHA-256 does not match the local manifest.")
threshold = state['threshold']
if type(threshold) not in (float, int) or not isfinite(threshold) or not 0 < threshold < 1:
    raise SystemExit("Checkpoint threshold must be a finite number between 0 and 1.")
rows = read_manifest(DEFAULT_MANIFEST)
validate_manifest(rows, dataset_paths(raw))
test = MRISlices(raw, rows, 'test', include_patient_id=True)
types = {r.patient_id: r.tumor_type for r in test.rows}
if (len(test), len(types)) != (439, 34):
    raise SystemExit("Expected 439 held-out slices from 34 patients.")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
model = UNet().to(device)
model.load_state_dict(state['model_state'])
model.eval()
out.mkdir(parents=True, exist_ok=True)
dice = PatientDice()
examples = []
worst = []
offset = 0
with torch.inference_mode():
    for images, masks, patients in DataLoader(test, batch_size=4):
        predictions = (model(images.to(device)).sigmoid() >= threshold).cpu()
        dice.update(predictions, masks, patients)
        for i, score in enumerate(binary_dice(predictions, masks).tolist()):
            j = offset + i
            entry = (score, j, predictions[i, 0].numpy().copy())
            if j in (0, len(test)//3, 2*len(test)//3):
                examples.append(entry)
            worst = sorted([*worst, entry], key=lambda entry: entry[:2])[:3]
        offset += len(patients)
scores = dice.scores()
by_type = defaultdict(list)
with (out/'per_patient.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['patient_id','tumor_type','dice'])
    for patient, score in sorted(scores.items()):
        by_type[types[patient]].append(score)
        writer.writerow([patient, types[patient], score])
summary = dict(epoch=state['epoch'], threshold=threshold, slices=len(test), patients=len(scores),
               validation_dice=state['validation_patient_macro_dice'], test_patient_macro_dice=dice.mean(),
               evaluation_grid='256x256', empty_mask_rule='Both empty scores 1',
               by_type={str(k): dict(patients=len(v), dice=mean(v)) for k,v in by_type.items()})
(out/'test_metrics.json').write_text(json.dumps(summary, indent=2))
for prefix, group in [('fixed', examples), ('lowest_slice_dice', worst)]:
    for rank, (score, index, prediction) in enumerate(group, 1):
        source = load_slice(raw / test.rows[index].filename)
        pred = Image.fromarray(prediction.astype('uint8')).resize(source.image.shape[::-1], Image.Resampling.NEAREST)
        fig, axes = plt.subplots(1, 3, figsize=(10, 4))
        for ax, title in zip(axes, ['MRI', 'Reference outline', 'Predicted outline']):
            ax.imshow(source.image, cmap='gray')
            ax.set_title(title)
            ax.axis('off')
        axes[1].contour(source.mask, levels=[0.5], colors=['lime'])
        if pred.getextrema() == (0, 1):
            axes[2].contour(pred, levels=[0.5], colors=['orange'])
        else:
            axes[2].set_title('Prediction empty' if pred.getextrema()[0] == 0 else 'Prediction fills image')
        fig.suptitle(f'{test.rows[index].filename} · slice Dice {score:.3f}')
        fig.savefig(out/f'{prefix}_{rank}.png', bbox_inches='tight', dpi=140)
        plt.close(fig)
print(json.dumps(summary, indent=2))
