from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf
import yaml

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover - optional dependency
    ort = None

from src.yolo.dataset import load_classes
from src.yolo.model import make_yolov3_model
from src.yolo.utils import (
    correct_yolo_boxes,
    decode_netout,
    do_nms,
    get_boxes,
    load_image_pixels,
)


def load_config(path: str):
    cfg = yaml.safe_load(open(path, "r", encoding="utf-8"))
    if cfg.get("base_config"):
        base = yaml.safe_load(open(cfg["base_config"], "r", encoding="utf-8"))
        merged = {**base, **cfg}
    else:
        merged = cfg
    if merged.get("classes_path"):
        merged["classes"] = load_classes(Path(merged["classes_path"]))
    return merged


def _infer_model_img_size(model):
    if ort is not None and hasattr(model, "get_inputs"):
        shape = model.get_inputs()[0].shape
        if len(shape) >= 3 and isinstance(shape[2], int):
            return int(shape[2])
    if hasattr(model, "input_shape"):
        shape = model.input_shape
        if shape and len(shape) >= 3 and isinstance(shape[1], int):
            return int(shape[1])
    return None


def load_model(weights_path: str, num_classes: int):
    if weights_path.endswith(".onnx") and ort is not None:
        return ort.InferenceSession(weights_path, providers=["CPUExecutionProvider"])
    # Try to load as complete model first (if saved with model.save())
    try:
        model = tf.keras.models.load_model(weights_path, compile=False)
        return model
    except Exception:
        # Fallback: create architecture and load weights
        model = make_yolov3_model(num_classes=num_classes)
        model.load_weights(weights_path)
        return model


def infer_image(
    image_path: str,
    weights_path: str,
    config_path: str,
    conf_threshold: float | None = None,
    nms_iou: float | None = None,
):
    base = load_config(config_path)
    labels = base["classes"]
    anchors = base["anchors"]
    conf_threshold = conf_threshold if conf_threshold is not None else base["conf_threshold"]
    nms_iou = nms_iou if nms_iou is not None else base["nms_iou"]

    # Load original image to get its dimensions
    import cv2
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise ValueError(f"Could not load image from {image_path}")
    original_h, original_w = original_image.shape[:2]
    
    try:
        model = load_model(weights_path, num_classes=len(labels))
    except (ValueError, OSError) as exc:
        error_msg = str(exc)
        if "mismatch" in error_msg.lower() or "shape" in error_msg.lower():
            raise ValueError(
                f"Weights/classes mismatch. The model was trained with a different number of classes. "
                f"Config has {len(labels)} classes: {labels}. "
                f"Make sure the config classes match the weights file."
            ) from exc
        raise

    img_size = base.get("img_size") or _infer_model_img_size(model) or 416
    image = load_image_pixels(image_path, (img_size, img_size))
    if ort is not None and hasattr(model, "get_inputs"):
        input_name = model.get_inputs()[0].name
        yhat = model.run(None, {input_name: image.astype(np.float32)})
    else:
        yhat = model.predict(image, verbose=0)

    boxes = []
    for i in range(len(yhat)):
        boxes += decode_netout(
            yhat[i][0],
            anchors[i],
            conf_threshold,
            img_size,
            img_size,
        )

    # Correct boxes from network size (img_size x img_size) to original image size
    correct_yolo_boxes(boxes, original_h, original_w, img_size, img_size)
    do_nms(boxes, nms_iou)
    v_boxes, v_labels, v_scores = get_boxes(boxes, labels, conf_threshold)
    return v_boxes, v_labels, v_scores
