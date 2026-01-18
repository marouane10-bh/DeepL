from __future__ import annotations

import numpy as np


def iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area_a = max(0.0, (box_a[2] - box_a[0])) * max(0.0, (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0])) * max(0.0, (box_b[3] - box_b[1]))
    union = area_a + area_b - inter + 1e-9
    return inter / union


def greedy_match(dets, trks, iou_thresh):
    matches = []
    unmatched_dets = list(range(len(dets)))
    unmatched_trks = list(range(len(trks)))

    if len(dets) == 0 or len(trks) == 0:
        return matches, unmatched_dets, unmatched_trks

    iou_matrix = np.zeros((len(dets), len(trks)), dtype=np.float32)
    for d, det in enumerate(dets):
        for t, trk in enumerate(trks):
            iou_matrix[d, t] = iou(det, trk)

    while True:
        idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
        if iou_matrix[idx] < iou_thresh:
            break
        d, t = int(idx[0]), int(idx[1])
        matches.append((d, t))
        iou_matrix[d, :] = -1
        iou_matrix[:, t] = -1
        if d in unmatched_dets:
            unmatched_dets.remove(d)
        if t in unmatched_trks:
            unmatched_trks.remove(t)

    return matches, unmatched_dets, unmatched_trks
