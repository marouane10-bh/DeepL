import numpy as np

from src.yolo.utils import BoundBox, do_nms


def test_do_nms():
    box1 = BoundBox(0, 0, 10, 10, 0.9, np.array([0.9, 0.1]))
    box2 = BoundBox(1, 1, 9, 9, 0.8, np.array([0.8, 0.2]))
    boxes = [box1, box2]
    do_nms(boxes, 0.5)
    assert boxes[1].classes[0] == 0
