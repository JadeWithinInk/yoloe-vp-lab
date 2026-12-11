from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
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


def mask_iou(pm: np.ndarray, gm: np.ndarray, pb: np.ndarray, gb: np.ndarray) -> np.ndarray:
    out = np.zeros((len(pm), len(gm)), dtype=np.float32)
    if len(pm) == 0 or len(gm) == 0:
        return out
    h, w = pm.shape[1:]
    for i, j in zip(*np.nonzero(box_iou(pb, gb) > 0)):
        x0 = int(max(min(pb[i, 0], gb[j, 0]), 0))
        y0 = int(max(min(pb[i, 1], gb[j, 1]), 0))
        x1 = int(min(np.ceil(max(pb[i, 2], gb[j, 2])), w))
        y1 = int(min(np.ceil(max(pb[i, 3], gb[j, 3])), h))
        a, b = pm[i, y0:y1, x0:x1], gm[j, y0:y1, x0:x1]
        union = np.logical_or(a, b).sum()
        if union:
            out[i, j] = np.logical_and(a, b).sum() / union
    return out


@dataclass
class Labels:
    boxes: np.ndarray
    cls: np.ndarray
    polygons: list[np.ndarray | None]

    @property
    def has_masks(self) -> bool:
        return len(self.polygons) > 0 and all(p is not None for p in self.polygons)

    def masks(self, h: int, w: int) -> np.ndarray:
        out = np.zeros((len(self.polygons), h, w), dtype=np.uint8)
        for k, p in enumerate(self.polygons):
            cv2.fillPoly(out[k], [np.round(p).astype(np.int32)], 1)
        return out.astype(bool)


def load_labels(txt: Path, w: int, h: int) -> Labels:
    boxes, cls, polys = [], [], []
    if txt.exists():
        for line in txt.read_text().splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c, xs = int(float(v[0])), np.asarray(v[1:], dtype=np.float32)
            if len(xs) == 4:
                cx, cy, bw, bh = xs * [w, h, w, h]
                boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                polys.append(None)
            else:
                p = xs[: len(xs) // 2 * 2].reshape(-1, 2) * [w, h]
                boxes.append([*p.min(0), *p.max(0)])
                polys.append(p)
            cls.append(c)
    return Labels(np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(cls, np.int64), polys)


def load_yolo_labels(txt: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    lb = load_labels(txt, w, h)
    return lb.boxes, lb.cls


def greedy_match(iou: np.ndarray, thr: float) -> list[tuple[int, int, float]]:
    matched = np.zeros(iou.shape[1], bool)
    pairs = []
    for i in range(iou.shape[0]):
        cand = np.where(~matched & (iou[i] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(iou[i, cand])]
            matched[j] = True
            pairs.append((i, int(j), float(iou[i, j])))
    return pairs


@dataclass
class ClassStat:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    iou_sum: float = 0.0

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

    @property
    def mean_iou(self) -> float:
        return self.iou_sum / self.tp if self.tp else 0.0

    def add(self, n_pred: int, n_gt: int, pairs: list[tuple[int, int, float]]) -> None:
        self.tp += len(pairs)
        self.fp += n_pred - len(pairs)
        self.fn += n_gt - len(pairs)
        self.iou_sum += sum(p[2] for p in pairs)


def _total(stats: list[ClassStat]) -> ClassStat:
    t = ClassStat()
    for s in stats:
        t.tp, t.fp, t.fn, t.iou_sum = t.tp + s.tp, t.fp + s.fp, t.fn + s.fn, t.iou_sum + s.iou_sum
    return t


@dataclass
class Evaluator:
    num_classes: int
    iou_thr: float = 0.5
    stats: list[ClassStat] = field(default_factory=list)
    mask_stats: list[ClassStat] = field(default_factory=list)
    mask_images: int = 0

    def __post_init__(self):
        self.stats = [ClassStat() for _ in range(self.num_classes)]
        self.mask_stats = [ClassStat() for _ in range(self.num_classes)]

    def update(self, pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls, pred_masks=None, gt_masks=None) -> None:
        order = np.argsort(-np.asarray(pred_conf))
        pred_boxes = np.asarray(pred_boxes).reshape(-1, 4)[order]
        pred_cls = np.asarray(pred_cls)[order]
        gt_boxes, gt_cls = np.asarray(gt_boxes).reshape(-1, 4), np.asarray(gt_cls)
        use_mask = pred_masks is not None and gt_masks is not None
        if use_mask:
            pred_masks = np.asarray(pred_masks)[order]
            self.mask_images += 1
        for c in range(self.num_classes):
            pi, gi = np.where(pred_cls == c)[0], np.where(gt_cls == c)[0]
            pb, gb = pred_boxes[pi], gt_boxes[gi]
            self.stats[c].add(len(pi), len(gi), greedy_match(box_iou(pb, gb), self.iou_thr))
            if use_mask:
                miou = mask_iou(pred_masks[pi], gt_masks[gi], pb, gb)
                self.mask_stats[c].add(len(pi), len(gi), greedy_match(miou, self.iou_thr))

    def total(self) -> ClassStat:
        return _total(self.stats)

    def mask_total(self) -> ClassStat:
        return _total(self.mask_stats)
