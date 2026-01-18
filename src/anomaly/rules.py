from __future__ import annotations

from collections import Counter
from typing import Dict, List


def anomaly_score(labels: List[str]) -> float:
    counts = Counter(labels)
    score = 0.0
    if counts.get("weapon", 0) > 0 and counts.get("person", 0) >= 3:
        score += 0.6
    if counts.get("mask", 0) > 0 and counts.get("person", 0) >= 1:
        score += 0.3
    if counts.get("bag", 0) > 0 and counts.get("person", 0) == 0:
        score += 0.4
    if counts.get("unauthorized_vehicle", 0) > 0:
        score += 0.5
    return min(score, 1.0)


def format_alerts(labels: List[str]) -> List[str]:
    alerts = []
    if "weapon" in labels:
        alerts.append("weapon_detected")
    if "mask" in labels:
        alerts.append("mask_detected")
    if "bag" in labels and "person" not in labels:
        alerts.append("bag_abandoned")
    if "unauthorized_vehicle" in labels:
        alerts.append("unauthorized_vehicle")
    return alerts
