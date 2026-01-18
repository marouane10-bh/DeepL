import numpy as np

from src.yolo.utils import decode_netout


def test_decode_netout_shape():
    netout = np.zeros((13, 13, 255), dtype=np.float32)
    anchors = [10, 13, 16, 30, 33, 23]
    boxes = decode_netout(netout, anchors, 0.5, 416, 416)
    assert isinstance(boxes, list)
