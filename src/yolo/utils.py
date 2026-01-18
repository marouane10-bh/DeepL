from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class BoundBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    objness: float
    classes: np.ndarray

    def get_label(self) -> int:
        return int(np.argmax(self.classes))

    def get_score(self) -> float:
        return float(self.classes[self.get_label()])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_image_pixels(filename: str, shape: Tuple[int, int]):
    """Load and preprocess image for YOLO network.
    
    Resizes image to network input size while maintaining aspect ratio (letterbox style).
    """
    image = cv2.imread(filename)
    if image is None:
        raise ValueError(f"Could not load image from {filename}. Please check if the file exists and is a valid image format.")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Letterbox resize: maintain aspect ratio and pad with black
    h, w = image.shape[:2]
    net_h, net_w = shape
    
    # Calculate scaling to fit image in network size
    scale = min(net_w / w, net_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create black canvas
    canvas = np.zeros((net_h, net_w, 3), dtype=np.uint8)
    
    # Center the resized image
    y_offset = (net_h - new_h) // 2
    x_offset = (net_w - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    image = canvas.astype("float32") / 255.0
    return np.expand_dims(image, 0)


def decode_netout(netout, anchors, obj_thresh, net_h, net_w):
    grid_h, grid_w = netout.shape[:2]
    num_boxes = 3
    netout = netout.reshape((grid_h, grid_w, num_boxes, -1))
    boxes = []
    netout[..., :2] = sigmoid(netout[..., :2])
    netout[..., 4:] = sigmoid(netout[..., 4:])

    for i in range(grid_h):
        for j in range(grid_w):
            for b in range(num_boxes):
                x, y, w, h = netout[i, j, b, :4]
                objectness = netout[i, j, b, 4]
                if objectness <= obj_thresh:
                    continue
                classes = netout[i, j, b, 5:]
                x = (j + x) / grid_w
                y = (i + y) / grid_h
                w = anchors[2 * b] * np.exp(w) / net_w
                h = anchors[2 * b + 1] * np.exp(h) / net_h
                xmin = x - w / 2
                ymin = y - h / 2
                xmax = x + w / 2
                ymax = y + h / 2
                boxes.append(BoundBox(xmin, ymin, xmax, ymax, objectness, classes))
    return boxes


def correct_yolo_boxes(boxes, image_h, image_w, net_h, net_w):
    """Correct bounding boxes from network input size to original image size.

    Accounts for letterbox padding used during preprocessing.
    """
    # Scale from original image to network input.
    scale = min(net_w / image_w, net_h / image_h)
    new_w = image_w * scale
    new_h = image_h * scale
    x_offset = (net_w - new_w) / 2.0
    y_offset = (net_h - new_h) / 2.0

    for box in boxes:
        # Map from normalized net coords -> net pixels -> original pixels.
        box.xmin = int((box.xmin * net_w - x_offset) / scale)
        box.xmax = int((box.xmax * net_w - x_offset) / scale)
        box.ymin = int((box.ymin * net_h - y_offset) / scale)
        box.ymax = int((box.ymax * net_h - y_offset) / scale)

        # Clamp to image boundaries
        box.xmin = max(0, min(box.xmin, image_w - 1))
        box.xmax = max(0, min(box.xmax, image_w - 1))
        box.ymin = max(0, min(box.ymin, image_h - 1))
        box.ymax = max(0, min(box.ymax, image_h - 1))


def bbox_iou(box1: BoundBox, box2: BoundBox) -> float:
    intersect_w = max(0, min(box1.xmax, box2.xmax) - max(box1.xmin, box2.xmin))
    intersect_h = max(0, min(box1.ymax, box2.ymax) - max(box1.ymin, box2.ymin))
    intersect = intersect_w * intersect_h
    w1 = box1.xmax - box1.xmin
    h1 = box1.ymax - box1.ymin
    w2 = box2.xmax - box2.xmin
    h2 = box2.ymax - box2.ymin
    union = w1 * h1 + w2 * h2 - intersect
    if union == 0:
        return 0.0
    return intersect / union


def do_nms(boxes, nms_thresh):
    """Non-Maximum Suppression to remove duplicate detections.
    
    For each class, keeps only the box with highest confidence when boxes overlap.
    Uses a more aggressive approach: sorts once and suppresses all overlapping boxes.
    """
    if not boxes:
        return
    num_classes = len(boxes[0].classes)
    
    for c in range(num_classes):
        # Get indices of boxes with non-zero confidence for this class
        valid_indices = [i for i in range(len(boxes)) if boxes[i].classes[c] > 0]
        if len(valid_indices) <= 1:
            continue
        
        # Sort by confidence (highest first)
        valid_indices.sort(key=lambda i: boxes[i].classes[c], reverse=True)
        
        # Suppress overlapping boxes
        for i_idx, i in enumerate(valid_indices):
            if boxes[i].classes[c] == 0:
                continue
            for j_idx in range(i_idx + 1, len(valid_indices)):
                j = valid_indices[j_idx]
                if boxes[j].classes[c] == 0:
                    continue
                # If boxes overlap significantly, suppress the one with lower confidence
                iou = bbox_iou(boxes[i], boxes[j])
                if iou >= nms_thresh:
                    boxes[j].classes[c] = 0


def get_boxes(boxes, labels, thresh):
    """Extract valid boxes with their labels and scores.
    
    For each box, only the class with the highest score above threshold is kept.
    This prevents duplicate boxes for the same object.
    """
    v_boxes, v_labels, v_scores = [], [], []
    for box in boxes:
        # Find the class with the highest score
        class_scores = box.classes
        max_class_idx = int(np.argmax(class_scores))
        max_score = float(class_scores[max_class_idx])
        
        # Only add if the score is above threshold
        if max_score > thresh:
            v_boxes.append(box)
            v_labels.append(labels[max_class_idx])
            v_scores.append(max_score)
    
    # Additional filtering: remove boxes that are too similar (post-NMS cleanup)
    # This is a second pass to catch any remaining duplicates
    if len(v_boxes) > 1:
        # Sort by confidence (highest first)
        sorted_indices = sorted(range(len(v_boxes)), key=lambda i: v_scores[i], reverse=True)
        keep = [True] * len(v_boxes)
        
        for i_idx, i in enumerate(sorted_indices):
            if not keep[i]:
                continue
            for j_idx in range(i_idx + 1, len(sorted_indices)):
                j = sorted_indices[j_idx]
                if not keep[j]:
                    continue
                # Check IoU between boxes
                iou = bbox_iou(v_boxes[i], v_boxes[j])
                # If boxes overlap significantly and have same label, keep only the one with higher confidence
                # Use a lower threshold (0.15) for this second pass to be more aggressive
                if iou > 0.15 and v_labels[i] == v_labels[j]:
                    keep[j] = False
        
        # Filter out suppressed boxes
        v_boxes = [v_boxes[i] for i in range(len(v_boxes)) if keep[i]]
        v_labels = [v_labels[i] for i in range(len(v_labels)) if keep[i]]
        v_scores = [v_scores[i] for i in range(len(v_scores)) if keep[i]]
    
    return v_boxes, v_labels, v_scores


def draw_boxes(image, boxes, labels, scores, colors=None):
    """Draw bounding boxes on image with labels and scores.
    
    Args:
        image: Input image (numpy array)
        boxes: List of BoundBox objects
        labels: List of label strings
        scores: List of confidence scores
        colors: Optional dict mapping labels to (B, G, R) colors
    """
    if colors is None:
        # Default color palette (BGR format for OpenCV)
        default_colors = {
            'person': (255, 0, 0),      # Blue
            'car': (0, 255, 0),        # Green
            'dog': (0, 0, 255),        # Red
            'cat': (255, 165, 0),      # Orange
            'bicycle': (255, 0, 255),  # Magenta
            'bus': (0, 255, 255),      # Yellow
            'truck': (128, 0, 128),    # Purple
        }
        colors = default_colors
    
    for box, label, _score in zip(boxes, labels, scores):
        # Get color for this label, or use a default
        color = colors.get(label, (0, 255, 255))  # Default: Yellow
        
        # Draw rectangle
        cv2.rectangle(
            image,
            (int(box.xmin), int(box.ymin)),
            (int(box.xmax), int(box.ymax)),
            color,
            3,
        )
        
        # Prepare label text (label only)
        label_text = f"{label}"
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        
        # Draw background rectangle for text
        cv2.rectangle(
            image,
            (int(box.xmin), int(box.ymin) - text_height - 10),
            (int(box.xmin) + text_width, int(box.ymin)),
            color,
            -1,
        )
        
        # Draw text
        cv2.putText(
            image,
            label_text,
            (int(box.xmin), int(box.ymin) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),  # White text
            2,
        )
    return image
