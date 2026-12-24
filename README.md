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

Open `data.yaml`. The label files use class IDs `0`, `1`, and `2`, but the original meaning of each ID is not included in this project. Replace the placeholder names with the correct labels, for example:

```yaml
names:
  0: mature_coconut
  1: young_coconut
  2: green_coconut
```

Those example names are only examples. Use the actual categories that match the annotations. Class IDs in each `.txt` label must match the order and IDs in `data.yaml`.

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

## 7. Add more training data

For better results, add labeled images with varied lighting, camera angles, distances, backgrounds, and coconut stages. Put the images and matching YOLO `.txt` labels in the source folders used by `prepare-split` (`valid/images/` and `valid/labels/`), then regenerate the split with `--force` and train again. Keep a separate set of unseen images for a realistic final check.

The current dataset is small, so use the first model as a baseline. The Python script runs on a computer; using the model with a phone camera requires exporting the checkpoint and integrating it into a mobile app.
