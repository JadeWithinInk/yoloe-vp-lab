from types import SimpleNamespace

import numpy as np
import pytest

from yoloe_vp_lab.rfdetr_backend import RFDETRModel, is_rfdetr, valid_resolution


class _FakeRF:
    class_names = ["sack", "box"]
    model_config = SimpleNamespace(resolution=384)

    def __init__(self):
        self.seen = None

    def predict(self, rgb, threshold, include_source_image):
        self.seen = rgb
        h, w = rgb.shape[:2]
        mask = np.zeros((3, h, w), bool)
        mask[0, 2:6, 3:9] = True
        mask[1, 0:2, 0:2] = True
        return SimpleNamespace(
            xyxy=np.array([[3, 2, 9, 6], [0, 0, 2, 2], [1, 1, 3, 3]], np.float32),
            confidence=np.array([0.9, 0.8, 0.7], np.float32),
            class_id=np.array([1, 0, 2]),
            mask=mask,
            data={"class_name": np.array(["box", "sack", "__background__"])},
        )


def _adapter():
    m = RFDETRModel.__new__(RFDETRModel)
    m.m = m._runner = _FakeRF()
    m.ckpt = "x.pth"
    m.names = {0: "sack", 1: "box"}
    m._name_to_id = {"sack": 0, "box": 1}
    return m


def test_adapter_maps_by_name_and_drops_background():
    m = _adapter()
    img = np.zeros((10, 12, 3), np.uint8)
    img[..., 0] = 255
    r = m.predict(img, conf=0.5)[0]
    assert m.m.seen[0, 0, 2] == 255 and m.m.seen[0, 0, 0] == 0
    assert r.boxes.cls.tolist() == [1.0, 0.0]
    assert np.allclose(r.boxes.conf.numpy(), [0.9, 0.8])
    assert r.masks.data.shape == (2, 10, 12) and int(r.masks.data[0].sum()) == 24
    assert r.orig_shape == (10, 12)
    assert len(r.masks.xyn) == 2


def test_adapter_empty_result():
    m = _adapter()
    m.m.predict = lambda rgb, **_: SimpleNamespace(xyxy=np.zeros((0, 4)), confidence=np.zeros(0),
                                                    class_id=np.zeros(0, int), mask=np.zeros((0, 10, 12), bool),
                                                    data={"class_name": np.array([])})
    m._runner = m.m
    r = m.predict(np.zeros((10, 12, 3), np.uint8))[0]
    assert len(r.boxes) == 0 and r.masks is not None and r.masks.data.shape[0] == 0


def test_is_rfdetr_and_resolution():
    rfdetr = pytest.importorskip("rfdetr")
    assert is_rfdetr("rfdetr-seg-small") and is_rfdetr("runs/x/checkpoint_best_total.pth")
    assert not is_rfdetr("yolo11s-seg.pt")
    with pytest.warns(UserWarning):
        assert valid_resolution(rfdetr.RFDETRSegSmall, 640) == 648
    assert valid_resolution(rfdetr.RFDETRSegNano, 312) == 312
