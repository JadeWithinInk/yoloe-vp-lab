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


def test_mask_iou_and_seg_labels(tmp_path):
    from yoloe_vp_lab.metrics import SparseMask, load_labels, mask_iou

    f = tmp_path / "a.txt"
    f.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n1 0.8 0.8 0.2 0.2\n")
    lb = load_labels(f, 100, 100)
    assert lb.cls.tolist() == [0, 1]
    assert np.allclose(lb.boxes[0], [10, 10, 50, 50])
    assert lb.polygons[1] is None and not lb.has_masks

    gm = np.zeros((100, 100), bool)
    gm[10:50, 10:50] = True
    p0 = np.zeros((100, 100), bool)
    p0[10:50, 10:30] = True
    p1 = np.zeros((100, 100), bool)
    p1[60:70, 60:70] = True
    iou = mask_iou([SparseMask.from_dense(p0), SparseMask.from_dense(p1)], [SparseMask.from_dense(gm)])
    assert np.isclose(iou[0, 0], 0.5) and iou[1, 0] == 0


def test_polygon_mask_includes_last_row_col():
    from yoloe_vp_lab.metrics import SparseMask, sparse_iou

    poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float64)
    g = SparseMask.from_polygon(poly, 100, 100)
    assert g.m.shape == (11, 11) and g.area == 121
    inner = np.zeros((100, 100), bool)
    inner[0:10, 0:10] = True
    assert np.isclose(sparse_iou(SparseMask.from_dense(inner), g), 100 / 121)
    edge = SparseMask.from_polygon(np.array([[90, 90], [99.6, 90], [99.6, 99.6], [90, 99.6]]), 100, 100)
    assert edge.m.shape == (10, 10)


def test_evaluator_mask_stats():
    from yoloe_vp_lab.metrics import SparseMask

    gm = np.zeros((100, 100), bool)
    gm[0:40, 0:40] = True
    pm = np.zeros((100, 100), bool)
    pm[0:40, 0:20] = True
    g, p = [SparseMask.from_dense(gm)], [SparseMask.from_dense(pm)]
    ev = Evaluator(1)
    box = np.array([[0, 0, 40, 40]], np.float32)
    ev.update(box, np.array([0]), np.array([0.9]), box, np.array([0]), p, g)
    assert ev.total().tp == 1
    m = ev.mask_total()
    assert (m.tp, m.fp, m.fn) == (1, 0, 0) and np.isclose(m.mean_iou, 0.5)
    ev2 = Evaluator(1, iou_thr=0.6)
    ev2.update(box, np.array([0]), np.array([0.9]), box, np.array([0]), p, g)
    assert (ev2.mask_total().tp, ev2.mask_total().fn) == (0, 1)
    ev3 = Evaluator(1)
    ev3.update(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), box, np.array([3]))
    assert ev3.gt_out_of_range == 1


def test_autolabel_writer(tmp_path):
    from yoloe_vp_lab.autolabel import Detection, Writer, choose_bucket, format_line, unique_stem

    assert choose_bucket([0.9, 0.7], 0.6, "review") == "auto"
    assert choose_bucket([0.9, 0.3], 0.6, "review") == "review"
    assert choose_bucket([], 0.6, "skip") is None
    seg = Detection(1, 0.9, np.array([0, 0, 1, 1.0]), np.array([[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]))
    assert format_line(seg).split()[0] == "1" and len(format_line(seg).split()) == 7
    box = Detection(0, 0.9, np.array([0.2, 0.2, 0.6, 0.4]), None)
    assert [round(float(x), 3) for x in format_line(box).split()[1:]] == [0.4, 0.3, 0.4, 0.2]

    src = tmp_path / "src" / "d1"
    src.mkdir(parents=True)
    img = src / "x.jpg"
    img.write_bytes(b"jpg")
    seen = set()
    stem = unique_stem(img, tmp_path / "src", seen)
    assert stem == "d1__x" and unique_stem(img, tmp_path / "src", seen) == "d1__x_1"
    w = Writer(tmp_path / "out", ["a", "b"])
    w.add(img, stem, "auto", [seg, box])
    s = w.finish({})
    assert (tmp_path / "out/auto/images/d1__x.jpg").exists()
    assert len((tmp_path / "out/auto/labels/d1__x.txt").read_text().splitlines()) == 2
    assert s["buckets"] == {"auto": 1} and s["instances"] == {"a": 1, "b": 1}
    assert "names:" in (tmp_path / "out/data.yaml").read_text()


def test_pred_masks_empty_seg_counts_fn():
    from types import SimpleNamespace

    from yoloe_vp_lab.evaluate import pred_masks
    from yoloe_vp_lab.metrics import SparseMask

    r = SimpleNamespace(masks=None, boxes=[], _task="segment")
    assert pred_masks(r, 10, 20) == []
    g = np.ones((10, 20), bool)
    ev = Evaluator(1)
    ev.update(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.array([[0, 0, 20, 10.0]]), np.array([0]),
              [], [SparseMask.from_dense(g)])
    assert ev.mask_total().fn == 1 and ev.mask_images == 1
    assert pred_masks(SimpleNamespace(masks=None, boxes=[], _task=None), 10, 20) is None


def test_pred_masks_sparse_from_tensor():
    from types import SimpleNamespace

    import torch

    from yoloe_vp_lab.evaluate import pred_masks

    data = torch.zeros(2, 30, 40)
    data[0, 5:10, 7:20] = 1
    r = SimpleNamespace(masks=SimpleNamespace(data=data), boxes=[0, 0], _task="segment")
    pm = pred_masks(r, 30, 40)
    assert (pm[0].x0, pm[0].y0, pm[0].m.shape, pm[0].area) == (7, 5, (5, 13), 65)
    assert pm[1].area == 0


def test_label_for_nested(tmp_path):
    from yoloe_vp_lab.evaluate import label_for

    img = tmp_path / "images" / "test" / "truck1" / "a.jpg"
    lbl = tmp_path / "labels" / "test" / "truck1" / "a.txt"
    lbl.parent.mkdir(parents=True)
    lbl.write_text("")
    assert label_for(img, tmp_path / "images" / "test", tmp_path / "labels" / "test") == lbl
