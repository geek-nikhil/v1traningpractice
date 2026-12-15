# v1traningpractice

Colab training notebook for the 3-class fire / smoke / person detector.

| File | Purpose |
|---|---|
| `train_3class_colab.ipynb` | mount Drive, unzip the dataset, fine-tune, validate, export ONNX |

The dataset and the recovered checkpoint are kept outside git (1 GB+ / 52 MB):

| Drive file | Contents |
|---|---|
| `dataset_3class.zip` | 5,849 train / 1,350 val images — 6,479 People, 4,505 Fire, 4,623 Smoke boxes |
| `3class_recovered.pt` | trainable YOLOv8m, `nc=3`, weights recovered from `3class_split_fp32.onnx` |

Upload both to the **root of Google Drive** before running the notebook.

## Dataset

Class order is fixed: `0 People, 1 Fire, 2 Smoke` (the edge-box config depends on it).

Sources: D-Fire (class 0 = smoke, 1 = fire, remapped), COCO val2017 person subset,
hard frames from the client clips.

The training fixes the defect where smoke plumes were classified as fire
(electrical-fault clip: fire 0.83 / smoke 0.43 -> 105 fire frames, 0 smoke at 0.45).

## Run

Open `train_3class_colab.ipynb` in Colab, set the runtime to **T4 GPU**, and run the
cells. Checkpoints go to `MyDrive/runs/3class_ft2` so they survive a disconnect.

## Static-glare (flicker) filter

| File | Purpose |
|---|---|
| `docs/flicker-logic.md` | design of the per-box IoU static-glare filter, constants, latch/unlatch rules, limits |
| `scripts/flicker_filter.py` | the `FlickerFilter` module (no dependencies beyond numpy) |

Tracks each fire detection over time and suppresses it when confidence, centre and area
are statistically frozen — lamps, LEDs, headlights and sun glare stop firing alerts,
while a real flame that starts moving unlatches on the next frame.
