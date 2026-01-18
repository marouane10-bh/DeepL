from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, List

import numpy as np


class DriftDetector:
    def __init__(self, window_size: int = 200, threshold: float = 0.2):
        self.window_size = window_size
        self.threshold = threshold
        self.history: Deque[List[str]] = deque(maxlen=window_size)
        self.baseline = None

    def update(self, labels: List[str]) -> bool:
        self.history.append(labels)
        if len(self.history) < self.window_size:
            return False
        current = self._distribution(self.history)
        if self.baseline is None:
            self.baseline = current
            return False
        kl = self._kl_divergence(current, self.baseline)
        return kl > self.threshold

    def _distribution(self, history: Deque[List[str]]):
        counts = Counter()
        for labels in history:
            counts.update(labels)
        total = sum(counts.values()) + 1e-9
        return {k: v / total for k, v in counts.items()}

    def _kl_divergence(self, p: Dict[str, float], q: Dict[str, float]) -> float:
        keys = set(p.keys()) | set(q.keys())
        kl = 0.0
        for k in keys:
            pk = p.get(k, 1e-9)
            qk = q.get(k, 1e-9)
            kl += pk * np.log(pk / qk)
        return float(kl)
