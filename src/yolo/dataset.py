from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class Sample:
    image_path: Path
    label_path: Path


def load_classes(classes_path: Path) -> List[str]:
    with open(classes_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_label_file(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    labels = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
            labels.append((cls_id, cx, cy, w, h))
    return labels


def augment_image(image, blur=False, low_light=False):
    if blur:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    if low_light:
        image = (image * 0.6).astype(np.uint8)
    return image


def load_dataset(data_dir: str) -> List[Sample]:
    data_path = Path(data_dir)
    images_dir = data_path / "images"
    labels_dir = data_path / "labels"
    samples = []
    for img_path in sorted(images_dir.glob("*.jpg")):
        label_path = labels_dir / (img_path.stem + ".txt")
        if label_path.exists():
            samples.append(Sample(img_path, label_path))
    return samples


def yolo_generator(samples: List[Sample], img_size: int, blur=False, low_light=False):
    for sample in samples:
        image = cv2.imread(str(sample.image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (img_size, img_size))
        image = augment_image(image, blur=blur, low_light=low_light)
        image = image.astype("float32") / 255.0
        labels = parse_label_file(sample.label_path)
        yield image, labels
