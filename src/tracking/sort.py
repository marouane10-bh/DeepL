from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.tracking.utils import greedy_match


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    hits: int
    no_losses: int


class Sort:
    def __init__(self, max_age: int = 10, min_hits: int = 3, iou_thresh: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_thresh = iou_thresh
        self.tracks: List[Track] = []
        self._id_iter = itertools.count(1)

    def update(self, detections: List[np.ndarray]) -> List[Tuple[np.ndarray, int]]:
        dets = [np.array(d, dtype=np.float32) for d in detections]
        trk_boxes = [t.bbox for t in self.tracks]
        matches, unmatched_dets, unmatched_trks = greedy_match(dets, trk_boxes, self.iou_thresh)

        for det_idx, trk_idx in matches:
            self.tracks[trk_idx].bbox = dets[det_idx]
            self.tracks[trk_idx].hits += 1
            self.tracks[trk_idx].no_losses = 0

        for trk_idx in unmatched_trks:
            self.tracks[trk_idx].no_losses += 1

        for det_idx in unmatched_dets:
            self.tracks.append(
                Track(track_id=next(self._id_iter), bbox=dets[det_idx], hits=1, no_losses=0)
            )

        self.tracks = [t for t in self.tracks if t.no_losses <= self.max_age]

        results = []
        for t in self.tracks:
            if t.hits >= self.min_hits or t.no_losses == 0:
                results.append((t.bbox, t.track_id))
        return results
