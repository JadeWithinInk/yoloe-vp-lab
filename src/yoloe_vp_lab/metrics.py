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


@dataclass
class SparseMask:
    x0: int
    y0: int
    m: np.ndarray

    @property
    def area(self) -> int:
        return int(self.m.sum())

    @classmethod
    def from_dense(cls, dense: np.ndarray) -> "SparseMask":
        ys, xs = np.nonzero(dense)
        if len(ys) == 0:
            return cls(0, 0, np.zeros((0, 0), bool))
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        return cls(int(x0), int(y0), dense[y0:y1, x0:x1].astype(bool))

    @classmethod
    def from_polygon(cls, poly_px: np.ndarray, h: int, w: int) -> "SparseMask":
        pts = np.round(poly_px).astype(np.int32)
        x0, y0 = np.clip(pts.min(0), 0, [w, h])
        x1, y1 = np.clip(pts.max(0) + 1, 0, [w, h])
        crop = np.zeros((max(y1 - y0, 0), max(x1 - x0, 0)), np.uint8)
        if crop.size:
            cv2.fillPoly(crop, [pts - [x0, y0]], 1)
        return cls(int(x0), int(y0), crop.astype(bool))


def sparse_iou(a: SparseMask, b: SparseMask) -> float:
    ah, aw = a.m.shape
    bh, bw = b.m.shape
    x0, y0 = max(a.x0, b.x0), max(a.y0, b.y0)
    x1, y1 = min(a.x0 + aw, b.x0 + bw), min(a.y0 + ah, b.y0 + bh)
    inter = 0
    if x1 > x0 and y1 > y0:
        inter = int(np.logical_and(a.m[y0 - a.y0:y1 - a.y0, x0 - a.x0:x1 - a.x0],
                                   b.m[y0 - b.y0:y1 - b.y0, x0 - b.x0:x1 - b.x0]).sum())
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def mask_iou(pm: list[SparseMask], gm: list[SparseMask]) -> np.ndarray:
    out = np.zeros((len(pm), len(gm)), dtype=np.float32)
    for i, a in enumerate(pm):
        for j, b in enumerate(gm):
            out[i, j] = sparse_iou(a, b)
    return out


@dataclass
class Labels:
    boxes: np.ndarray
    cls: np.ndarray
    polygons: list[np.ndarray | None]

    @property
    def has_masks(self) -> bool:
        return len(self.polygons) > 0 and all(p is not None for p in self.polygons)

    def masks(self, h: int, w: int) -> list[SparseMask]:
        return [SparseMask.from_polygon(p, h, w) for p in self.polygons]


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
    gt_out_of_range: int = 0

    def __post_init__(self):
        self.stats = [ClassStat() for _ in range(self.num_classes)]
        self.mask_stats = [ClassStat() for _ in range(self.num_classes)]

    def update(self, pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls,
               pred_masks: list[SparseMask] | None = None, gt_masks: list[SparseMask] | None = None) -> None:
        order = np.argsort(-np.asarray(pred_conf), kind="stable")
        pred_boxes = np.asarray(pred_boxes).reshape(-1, 4)[order]
        pred_cls = np.asarray(pred_cls)[order]
        gt_boxes, gt_cls = np.asarray(gt_boxes).reshape(-1, 4), np.asarray(gt_cls)
        self.gt_out_of_range += int(((gt_cls < 0) | (gt_cls >= self.num_classes)).sum())
        use_mask = pred_masks is not None and gt_masks is not None
        if use_mask:
            pred_masks = [pred_masks[i] for i in order]
            self.mask_images += 1
        for c in range(self.num_classes):
            pi, gi = np.where(pred_cls == c)[0], np.where(gt_cls == c)[0]
            self.stats[c].add(len(pi), len(gi), greedy_match(box_iou(pred_boxes[pi], gt_boxes[gi]), self.iou_thr))
            if use_mask:
                miou = mask_iou([pred_masks[i] for i in pi], [gt_masks[j] for j in gi])
                self.mask_stats[c].add(len(pi), len(gi), greedy_match(miou, self.iou_thr))

    def total(self) -> ClassStat:
        return _total(self.stats)

    def mask_total(self) -> ClassStat:
        return _total(self.mask_stats)
