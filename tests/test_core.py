import json

import numpy as np

from yoloe_vp_lab.metrics import Evaluator, box_iou, load_yolo_labels
from yoloe_vp_lab.prompts import PromptSet


def test_box_iou():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], np.float32)
    iou = box_iou(a, b)[0]
    assert np.isclose(iou[0], 1.0)
    assert np.isclose(iou[1], 25 / 175, atol=1e-4)
    assert iou[2] == 0


def test_evaluator_counts():
    ev = Evaluator(2)
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    pred = np.array([[0, 0, 10, 10], [0, 0, 9, 10], [50, 50, 60, 60]], np.float32)
    ev.update(pred, np.array([0, 0, 1]), np.array([0.9, 0.8, 0.7]), gt, np.array([0, 1]))
    s0, s1 = ev.stats
    assert (s0.tp, s0.fp, s0.fn) == (1, 1, 0)
    assert (s1.tp, s1.fp, s1.fn) == (0, 1, 1)


def test_yolo_labels(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("1 0.5 0.5 0.2 0.4\n")
    boxes, cls = load_yolo_labels(f, 100, 50)
    assert cls.tolist() == [1]
    assert np.allclose(boxes[0], [40, 15, 60, 35])


def test_promptset_roundtrip(tmp_path):
    (tmp_path / "ref.jpg").write_bytes(b"")
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"classes": ["a", "b"], "references": [{"image": "ref.jpg", "boxes": [[1, 2, 3, 4, 1]]}]}))
    ps = PromptSet.load(p)
    assert ps.references[0].image == (tmp_path / "ref.jpg").resolve()
    assert ps.references[0].cls.tolist() == [1]
    out = tmp_path / "out" / "q.json"
    ps.dump(out)
    assert PromptSet.load(out).references[0].boxes.tolist() == [[1, 2, 3, 4]]
