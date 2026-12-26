# Coconut fruit detector

This project trains an Ultralytics YOLO object detector from images and bounding-box labels, then runs it on photos, folders, videos, or a webcam. The supplied dataset has 78 labeled images and class IDs `0`, `1`, and `2`.

## 1. Install the project

Open a terminal in this project folder. Python 3.9 or newer is recommended.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required package:

```bash
python -m pip install -r requirements.txt
```

## 2. Check the class names

Open `data.yaml`. The label files use class IDs `0`, `1`, and `2`. The current names are inferred from representative images: class `0` looks mature and brown, class `1` looks semi-mature and green/yellow, and class `2` looks young and green. Confirm this mapping with the dataset author if possible. If your annotations use different meanings, update the names to match, for example:

```yaml
names:
  0: mature_coconut
  1: young_coconut
  2: green_coconut
```

Those example names are only examples. Use the actual categories that match the annotations. Class IDs in each `.txt` label must match the order and IDs in `data.yaml`. A model trained before changing `data.yaml` keeps its old embedded names; train again for the updated names to appear in prediction output.

## 3. Prepare the training and validation folders

The provided files are under `valid/images/` and `valid/labels/`. Create a reproducible 80/20 train/validation split:

```bash
python main.py prepare-split
```

This copies matching image and label pairs into `dataset/train/` and `dataset/valid/`. Original files remain in `valid/`. If you want a different split, use for example `python main.py prepare-split --train-fraction 0.75 --seed 42`.

To rebuild an existing split, add `--force`:

```bash
python main.py prepare-split --force
```

YOLO label files must have one object per line in this format: `class_id x_center y_center width height`. The four coordinates are normalized between 0 and 1.

## 4. Train the detector

Start training from the small pretrained YOLO model:

```bash
python main.py train
```

The default run is 100 epochs at image size 640 with batch size 8. You can change these settings:

```bash
python main.py train --epochs 150 --imgsz 640 --batch 8
```

For the first NVIDIA GPU, add `--device 0`. To use the CPU, add `--device cpu`:

```bash
python main.py train --device 0
```

Training downloads the pretrained `yolov8n.pt` checkpoint if it is not already available. Training curves, validation samples, and weights are saved in a new folder under `runs/`. Use `weights/best.pt` for detection. `weights/last.pt` contains the weights from the final completed epoch.

## 5. Review training results

Open the newest training folder under `runs/`. Common files include:

- `results.csv` and `results.png` or `results.svg` for epoch-by-epoch metrics.
- `confusion_matrix.png` or `confusion_matrix.svg` for class confusion.
- `val_batch0_labels.jpg` for labeled validation examples.
- `val_batch0_pred.jpg` for model predictions on the same examples.
- `weights/best.pt` for the best checkpoint.

Check the prediction image against the label image. If boxes miss fruit or are too large, add or correct annotations and include more varied images before relying on the model.

## 6. Detect objects in an image or video

Run detection on one image:

```bash
python main.py predict path/to/photo.jpg
```

Run it on a video:

```bash
python main.py predict path/to/video.mp4
```

Run it on a folder or local webcam:

```bash
python main.py predict path/to/images
python main.py predict 0
```

The default checkpoint is `runs/coconut/weights/best.pt`. If your training run created a different folder name under `runs/`, pass that checkpoint explicitly:

```bash
python main.py predict path/to/photo.jpg --weights runs/<run-folder>/weights/best.pt
```

Annotated output is saved under `runs/predictions/`. To adjust detection sensitivity, pass a confidence threshold from 0 to 1, for example `--conf 0.4`.

Example prediction output:

![Coconut detector prediction example](docs/images/prediction-example.jpg)

## 7. Improve the model with more examples

The model can mistake leaves and debris for coconuts, or miss fruit on a whole tree, if it has not seen enough examples. Add varied images from the places and camera angles where you plan to use the detector, including whole-tree views with fruit at different distances.

Put each new image in `valid/images/` and create a matching `.txt` file in `valid/labels/`:

```text
valid/images/palm_with_coconuts.jpg
valid/labels/palm_with_coconuts.txt
```

For an image that contains coconuts, draw a box around each visible coconut fruit and put one YOLO label line in the `.txt` file for each fruit, with the correct class ID. Do not draw one box around the whole tree. Include distant and partly hidden fruit when it can be labeled clearly. For an image that contains **no coconuts**, leave the matching `.txt` file completely empty. For example, `dry_leaves.jpg` should have a matching empty `dry_leaves.txt`. The image and label filenames must match exactly, apart from the file extension.

Then regenerate the train/validation split and train again:

```bash
python main.py prepare-split --force
python main.py train
```

Include both coconut images and background-only images with leaves, branches, and debris. Keep a separate set of unseen images or videos for a realistic final check.

The current dataset is small, so use the first model as a baseline. The Python script runs on a computer; using the model with a phone camera requires exporting the checkpoint and integrating it into a mobile app.
