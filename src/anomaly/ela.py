from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageChops


def ela_score(image_bytes: bytes, quality: int = 75) -> float:
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer)
    diff = ImageChops.difference(img, recompressed)
    diff_np = np.array(diff).astype("float32") / 255.0
    return float(diff_np.mean())
