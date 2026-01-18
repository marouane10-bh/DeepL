from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class Box(BaseModel):
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    label: str
    score: float
    track_id: Optional[int] = None


class DetectResponse(BaseModel):
    boxes: List[Box]
    anomaly_score: float
    tamper_score: float
    drift_flag: bool
    alerts: List[str]
