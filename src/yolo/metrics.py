from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter + 1e-9
    return inter / union


def average_precision(scores, matches, total_gt):
    if total_gt == 0:
        return 0.0
    idxs = np.argsort(-np.array(scores))
    tp = 0
    fp = 0
    precisions = []
    recalls = []
    for idx in idxs:
        if matches[idx]:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / max(tp + fp, 1e-9))
        recalls.append(tp / total_gt)
    ap = 0.0
    for r in np.linspace(0, 1, 11):
        p = max([p for p, rc in zip(precisions, recalls) if rc >= r] + [0])
        ap += p / 11
    return ap


def mean_average_precision(preds, gts, num_classes, iou_thresh=0.5):
    ap_per_class = []
    for cls in range(num_classes):
        scores = []
        matches = []
        total_gt = 0
        for pred, gt in zip(preds, gts):
            gt_cls = [b for b in gt if b[4] == cls]
            pred_cls = [b for b in pred if b[4] == cls]
            total_gt += len(gt_cls)
            used = set()
            for pb in pred_cls:
                scores.append(pb[5])
                best_iou = 0
                best_idx = -1
                for i, gb in enumerate(gt_cls):
                    if i in used:
                        continue
                    iou = box_iou(pb, gb)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = i
                if best_iou >= iou_thresh and best_idx >= 0:
                    matches.append(True)
                    used.add(best_idx)
                else:
                    matches.append(False)
        ap_per_class.append(average_precision(scores, matches, total_gt))
    return float(np.mean(ap_per_class)) if ap_per_class else 0.0
