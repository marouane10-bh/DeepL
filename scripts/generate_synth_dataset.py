import argparse
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorbike",
    "bus",
    "truck",
    "bag",
    "weapon",
    "mask",
    "unauthorized_vehicle",
]


def random_box(img_w, img_h):
    w = random.randint(img_w // 10, img_w // 3)
    h = random.randint(img_h // 10, img_h // 3)
    x = random.randint(0, img_w - w)
    y = random.randint(0, img_h - h)
    return x, y, w, h


def to_yolo(x, y, w, h, img_w, img_h):
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    return cx, cy, w / img_w, h / img_h


def generate_image(path, label_path, img_w, img_h, blur, low_light):
    image = Image.new("RGB", (img_w, img_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(image)
    num_objs = random.randint(1, 5)
    labels = []
    for _ in range(num_objs):
        cls_id = random.randint(0, len(CLASSES) - 1)
        x, y, w, h = random_box(img_w, img_h)
        color = tuple(random.randint(50, 220) for _ in range(3))
        draw.rectangle([x, y, x + w, y + h], outline=color, width=2, fill=None)
        cx, cy, nw, nh = to_yolo(x, y, w, h, img_w, img_h)
        labels.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    if blur:
        image = image.filter(ImageFilter.GaussianBlur(radius=1.0))
    if low_light:
        image = image.point(lambda p: int(p * 0.6))

    image.save(path)
    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(labels))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-images", type=int, default=30)
    parser.add_argument("--img-size", type=int, default=416)
    parser.add_argument("--blur", action="store_true")
    parser.add_argument("--low-light", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output)
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "classes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(CLASSES))

    for i in range(args.num_images):
        name = f"{i:04d}"
        img_path = images_dir / f"{name}.jpg"
        lbl_path = labels_dir / f"{name}.txt"
        generate_image(
            img_path,
            lbl_path,
            args.img_size,
            args.img_size,
            args.blur,
            args.low_light,
        )

    print(f"Synthetic dataset generated at {out_dir}")


if __name__ == "__main__":
    main()
