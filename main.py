"""Train and run a YOLO coconut fruit detector."""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prepare_split(args: argparse.Namespace) -> None:
    """Split the currently supplied labeled images into train and validation."""
    source_images = ROOT / "valid" / "images"
    source_labels = ROOT / "valid" / "labels"
    if not source_images.is_dir() or not source_labels.is_dir():
        raise SystemExit("Expected valid/images and valid/labels in the project.")

    images = sorted(p for p in source_images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    pairs = [(im, source_labels / f"{im.stem}.txt") for im in images]
    missing = [str(im) for im, label in pairs if not label.is_file()]
    pairs = [(im, label) for im, label in pairs if label.is_file()]
    if missing:
        print(f"Skipping {len(missing)} image(s) without matching labels.")
    if len(pairs) < 2:
        raise SystemExit("Need at least two labeled images to create a train/validation split.")

    random.Random(args.seed).shuffle(pairs)
    split_at = max(1, min(len(pairs) - 1, round(len(pairs) * args.train_fraction)))
    destination = ROOT / "dataset"
    if destination.exists() and not args.force:
        raise SystemExit("dataset/ already exists. Use --force to replace its train/ and valid/ folders.")
    if args.force:
        for part in ("train", "valid"):
            shutil.rmtree(destination / part, ignore_errors=True)

    for part, selected in (("train", pairs[:split_at]), ("valid", pairs[split_at:])):
        image_dir, label_dir = destination / part / "images", destination / part / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for image, label in selected:
            shutil.copy2(image, image_dir / image.name)
            shutil.copy2(label, label_dir / label.name)

    print(f"Prepared {split_at} training and {len(pairs) - split_at} validation images in dataset/.")
    print("Review the class names in data.yaml before training; class IDs found in labels are 0, 1, and 2.")


def require_ultralytics():
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("Ultralytics is missing. Install project dependencies with: pip install -r requirements.txt")
    return YOLO


def train(args: argparse.Namespace) -> None:
    if not (ROOT / "data.yaml").is_file():
        raise SystemExit("data.yaml is missing. Add dataset paths and the correct names for classes 0, 1, and 2.")
    if not (ROOT / "dataset" / "train" / "images").is_dir():
        raise SystemExit("Training images are missing. Run: python main.py prepare-split")
    YOLO = require_ultralytics()
    model = YOLO(args.model)
    result = model.train(
        data=str(ROOT / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, project=str(ROOT / "runs"), name="coconut",
        patience=args.patience, device=args.device,
    )
    print(f"Training complete. Best model: {ROOT / 'runs' / 'coconut' / 'weights' / 'best.pt'}")


def predict(args: argparse.Namespace) -> None:
    if not Path(args.weights).is_file():
        raise SystemExit(f"Model weights not found: {args.weights}\nTrain first or pass a valid --weights path.")
    YOLO = require_ultralytics()
    model = YOLO(args.weights)
    results = model.predict(source=args.source, conf=args.conf, save=True, project=str(ROOT / "runs"), name="predictions")
    print(f"Saved predictions under {ROOT / 'runs' / 'predictions'}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and run a coconut fruit detector.")
    sub = parser.add_subparsers(dest="command", required=True)

    split_parser = sub.add_parser("prepare-split", help="Split the provided labeled images for training.")
    split_parser.add_argument("--train-fraction", type=float, default=0.8)
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument("--force", action="store_true", help="Replace generated dataset/train and dataset/valid folders.")
    split_parser.set_defaults(func=prepare_split)

    train_parser = sub.add_parser("train", help="Fine-tune a pretrained YOLO detector.")
    train_parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics checkpoint or model definition.")
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--imgsz", type=int, default=640)
    train_parser.add_argument("--batch", type=int, default=8)
    train_parser.add_argument("--patience", type=int, default=20)
    train_parser.add_argument("--device", default=None, help="For example 0 for the first GPU, or cpu.")
    train_parser.set_defaults(func=train)

    predict_parser = sub.add_parser("predict", help="Detect coconuts in an image, folder, or video.")
    predict_parser.add_argument("source", help="Image, folder, video, or webcam index such as 0.")
    predict_parser.add_argument("--weights", default=str(ROOT / "runs" / "coconut" / "weights" / "best.pt"))
    predict_parser.add_argument("--conf", type=float, default=0.25)
    predict_parser.set_defaults(func=predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
