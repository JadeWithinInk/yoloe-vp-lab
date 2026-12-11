from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_yolo_labels(txt: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    if not txt.exists():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    rows = [l.split() for l in txt.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    arr = np.asarray([[float(x) for x in r[:5]] for r in rows], dtype=np.float32)
    cls = arr[:, 0].astype(np.int64)
    cx, cy, bw, bh = arr[:, 1] * w, arr[:, 2] * h, arr[:, 3] * w, arr[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    return boxes, cls


@dataclass
class ClassStat:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass
class Evaluator:
    num_classes: int
    iou_thr: float = 0.5
    stats: list[ClassStat] = field(default_factory=list)

    def __post_init__(self):
        self.stats = [ClassStat() for _ in range(self.num_classes)]

    def update(self, pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls) -> None:
        order = np.argsort(-np.asarray(pred_conf))
        pred_boxes, pred_cls = np.asarray(pred_boxes)[order], np.asarray(pred_cls)[order]
        for c in range(self.num_classes):
            pb = pred_boxes[pred_cls == c].reshape(-1, 4)
            gb = np.asarray(gt_boxes)[np.asarray(gt_cls) == c].reshape(-1, 4)
            iou = box_iou(pb, gb)
            matched = np.zeros(len(gb), bool)
            tp = 0
            for i in range(len(pb)):
                if len(gb) == 0:
                    break
                cand = np.where(~matched & (iou[i] >= self.iou_thr))[0]
                if len(cand):
                    j = cand[np.argmax(iou[i, cand])]
                    matched[j] = True
                    tp += 1
            s = self.stats[c]
            s.tp += tp
            s.fp += len(pb) - tp
            s.fn += len(gb) - tp

    def total(self) -> ClassStat:
        t = ClassStat()
        for s in self.stats:
            t.tp, t.fp, t.fn = t.tp + s.tp, t.fp + s.fp, t.fn + s.fn
        return t
