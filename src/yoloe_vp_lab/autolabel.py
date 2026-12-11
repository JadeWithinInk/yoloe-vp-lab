from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

BUCKETS = ("auto", "review")


@dataclass
class Detection:
    cls: int
    conf: float
    box_xyxyn: np.ndarray
    polygon_n: np.ndarray | None


def simplify(poly_n: np.ndarray, w: int, h: int, eps_px: float) -> np.ndarray:
    if eps_px <= 0 or len(poly_n) < 4:
        return poly_n
    px = (poly_n * [w, h]).astype(np.float32).reshape(-1, 1, 2)
    out = cv2.approxPolyDP(px, eps_px, True).reshape(-1, 2) / [w, h]
    return out if len(out) >= 3 else poly_n


def format_line(d: Detection) -> str:
    if d.polygon_n is not None and len(d.polygon_n) >= 3:
        coords = np.clip(d.polygon_n, 0, 1).reshape(-1)
    else:
        x0, y0, x1, y1 = np.clip(d.box_xyxyn, 0, 1)
        coords = np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
    return f"{d.cls} " + " ".join(f"{v:.6f}" for v in coords)


def choose_bucket(confs: list[float], high: float, empty: str) -> str | None:
    if not confs:
        return None if empty == "skip" else empty
    return "auto" if min(confs) >= high else "review"


def extract(result, remap: np.ndarray, eps_px: float) -> list[Detection]:
    b = result.boxes
    if b is None or len(b) == 0:
        return []
    h, w = result.orig_shape
    cls = remap[b.cls.cpu().numpy().astype(np.int64)]
    conf = b.conf.cpu().numpy()
    xyxyn = b.xyxyn.cpu().numpy()
    polys = result.masks.xyn if result.masks is not None else [None] * len(cls)
    dets = []
    for k in range(len(cls)):
        if cls[k] < 0:
            continue
        p = polys[k]
        p = simplify(np.asarray(p), w, h, eps_px) if p is not None and len(p) >= 3 else None
        dets.append(Detection(int(cls[k]), float(conf[k]), xyxyn[k], p))
    return dets


class Writer:
    def __init__(self, out: Path, names: list[str], symlink: bool = False, vis: bool = False):
        self.out, self.names, self.symlink, self.vis = out, names, symlink, vis
        for bk in BUCKETS:
            (out / bk / "images").mkdir(parents=True, exist_ok=True)
            (out / bk / "labels").mkdir(parents=True, exist_ok=True)
            if vis:
                (out / bk / "vis").mkdir(parents=True, exist_ok=True)
        self.records: list[dict] = []
        self.cls_count: Counter = Counter()

    def add(self, img: Path, stem: str, bucket: str | None, dets: list[Detection], plot=None) -> None:
        rec = dict(image=str(img), bucket=bucket, n=len(dets),
                   min_conf=min((d.conf for d in dets), default=None))
        self.records.append(rec)
        if bucket is None:
            return
        dst = self.out / bucket / "images" / f"{stem}{img.suffix}"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if self.symlink:
            os.symlink(img.resolve(), dst)
        else:
            shutil.copy2(img, dst)
        lines = [format_line(d) for d in dets]
        (self.out / bucket / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        self.cls_count.update(self.names[d.cls] for d in dets)
        if self.vis and plot is not None:
            cv2.imwrite(str(self.out / bucket / "vis" / f"{stem}.jpg"), plot)

    def finish(self, meta: dict) -> dict:
        names_txt = "\n".join(self.names) + "\n"
        (self.out / "classes.txt").write_text(names_txt, encoding="utf-8")
        for bk in BUCKETS:
            (self.out / bk / "labels" / "classes.txt").write_text(names_txt, encoding="utf-8")
        yaml_lines = [
            f"path: {self.out.resolve()}",
            "train: [auto/images, review/images]",
            "val: auto/images  # 替换为金标准集路径",
            "names:",
            *[f"  {i}: {json.dumps(n, ensure_ascii=False)}" for i, n in enumerate(self.names)],
        ]
        (self.out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        counts = Counter(r["bucket"] or "skipped" for r in self.records)
        summary = dict(meta, images=len(self.records), buckets=dict(counts),
                       instances=dict(self.cls_count), records=self.records)
        (self.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary


def unique_stem(img: Path, root: Path, seen: set[str]) -> str:
    try:
        rel = img.relative_to(root) if root.is_dir() else Path(img.name)
    except ValueError:
        rel = Path(img.name)
    stem = "__".join(rel.with_suffix("").parts)
    base, k = stem, 1
    while stem in seen:
        stem, k = f"{base}_{k}", k + 1
    seen.add(stem)
    return stem
