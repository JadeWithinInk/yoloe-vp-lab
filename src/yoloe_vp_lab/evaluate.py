from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .metrics import Evaluator, SparseMask, load_labels
from .runner import class_names, list_images, to_numpy


def remap_classes(names: list[str], targets: list[str]) -> np.ndarray:
    remap = np.full(len(names), -1, np.int64)
    for i, n in enumerate(names):
        if n in targets:
            remap[i] = targets.index(n)
    if (remap < 0).all():
        raise SystemExit(f"模型类别与目标类别无交集: {names[:10]}...")
    return remap


def pred_masks(r, h: int, w: int) -> list[SparseMask] | None:
    if r.masks is None:
        if getattr(r, "boxes", None) is None or len(r.boxes) == 0:
            return [] if is_seg_result(r) else None
        return None
    data = r.masks.data
    out = []
    for i in range(len(data)):
        m = data[i] > 0.5
        if tuple(m.shape) != (h, w):
            import cv2

            out.append(SparseMask.from_dense(cv2.resize(m.cpu().numpy().astype(np.uint8), (w, h),
                                                        interpolation=cv2.INTER_NEAREST)))
            continue
        rows, cols = m.any(1).nonzero(), m.any(0).nonzero()
        if len(rows) == 0:
            out.append(SparseMask(0, 0, np.zeros((0, 0), bool)))
            continue
        y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
        out.append(SparseMask(x0, y0, m[y0:y1, x0:x1].cpu().numpy()))
    return out


def is_seg_result(r) -> bool:
    task = getattr(r, "_task", None) or getattr(getattr(r, "model", None), "task", None)
    return task == "segment"


def resolve_split(data_yaml: str, split: str) -> tuple[Path, Path, list[str]]:
    import yaml

    from .dataset import names_list

    d = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(d.get("path") or Path(data_yaml).parent)
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    rel = d.get(split)
    if not rel or isinstance(rel, list) or str(rel).endswith(".txt"):
        raise SystemExit(f"{data_yaml} 中没有单一的 {split} 图片目录")
    images = root / rel
    labels = root / Path(*[("labels" if p == "images" else p) for p in Path(rel).parts])
    return images, labels, names_list(d["names"])


def label_for(img: Path, images_dir: Path, labels_dir: Path) -> Path:
    try:
        cand = labels_dir / img.relative_to(images_dir).with_suffix(".txt")
        if cand.exists():
            return cand
    except ValueError:
        pass
    return labels_dir / f"{img.stem}.txt"


def evaluate(model, images_dir, labels_dir, gt_names: list[str], pred_kw: dict, iou_thr: float = 0.5) -> dict:
    remap = remap_classes(class_names(model), gt_names)
    ev = Evaluator(len(gt_names), iou_thr)
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    images = list_images(images_dir)
    if not images:
        raise SystemExit(f"{images_dir} 下没有图片")
    label_paths = [label_for(img, images_dir, labels_dir) for img in images]
    missing = sum(not p.exists() for p in label_paths)
    if missing == len(images):
        raise SystemExit(f"{labels_dir} 下找不到任何标签文件，请检查 --labels 路径")
    if missing:
        print(f"⚠ {missing}/{len(images)} 张图片没有标签文件，按无目标（负样本）计算")
    kw = dict(pred_kw, retina_masks=True)
    seg = getattr(model, "task", None) == "segment"
    lat = []
    for img, lp in zip(images, label_paths):
        t0 = time.perf_counter()
        r = model.predict(str(img), **kw)[0]
        r._task = "segment" if seg else None
        lat.append((time.perf_counter() - t0) * 1000)
        h, w = r.orig_shape
        pb, pc, pf = to_numpy(r)
        pc = remap[pc]
        keep = np.nonzero(pc >= 0)[0]
        gt = load_labels(lp, w, h)
        pm = pred_masks(r, h, w)
        use_mask = pm is not None and (gt.has_masks or len(gt.cls) == 0)
        ev.update(pb[keep], pc[keep], pf[keep], gt.boxes, gt.cls,
                  [pm[i] for i in keep] if use_mask else None, gt.masks(h, w) if use_mask else None)
    rows = []
    for name, s, m in [*zip(gt_names, ev.stats, ev.mask_stats), ("ALL", ev.total(), ev.mask_total())]:
        row = dict(cls=name, precision=s.precision, recall=s.recall, f1=s.f1, tp=s.tp, fp=s.fp, fn=s.fn)
        if ev.mask_images:
            row["mask"] = dict(precision=m.precision, recall=m.recall, f1=m.f1, mean_iou=m.mean_iou,
                               tp=m.tp, fp=m.fp, fn=m.fn)
        rows.append(row)
    lat_ms = np.asarray(lat[1:] or lat)
    return dict(images=len(images), mask_images=ev.mask_images, iou_thr=iou_thr, missing_labels=missing,
                gt_out_of_range=ev.gt_out_of_range,
                latency_ms_mean=float(lat_ms.mean()), latency_ms_p95=float(np.percentile(lat_ms, 95)),
                per_class=rows)


def print_report(rep: dict) -> None:
    has_mask = rep["mask_images"] > 0
    head = f"{'class':<20}{'boxP':>7}{'boxR':>7}{'boxF1':>7}"
    if has_mask:
        head += f"{'mskP':>7}{'mskR':>7}{'mskF1':>7}{'mIoU':>7}"
    print(head + f"{'TP':>6}{'FP':>6}{'FN':>6}")
    for r in rep["per_class"]:
        line = f"{r['cls']:<20}{r['precision']:7.3f}{r['recall']:7.3f}{r['f1']:7.3f}"
        if has_mask:
            m = r["mask"]
            line += f"{m['precision']:7.3f}{m['recall']:7.3f}{m['f1']:7.3f}{m['mean_iou']:7.3f}"
        print(line + f"{r['tp']:6d}{r['fp']:6d}{r['fn']:6d}")
    print(f"images={rep['images']} mask_images={rep['mask_images']} "
          f"latency(ms) mean={rep['latency_ms_mean']:.1f} p95={rep['latency_ms_p95']:.1f}")
    if has_mask:
        print("mIoU = 按 mask IoU 匹配成功的实例的平均 mask IoU；只统计 GT 为多边形标签的图片")
    if rep.get("gt_out_of_range"):
        print(f"⚠ {rep['gt_out_of_range']} 个 GT 的类别 id 超出类别表，未计入统计")


def save_report(rep: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


def weights_label(w) -> str:
    if not w:
        return "-"
    p = Path(str(w))
    if p.name in ("best.pt", "last.pt") and p.parent.name == "weights":
        return f"{p.parent.parent.name}/{p.name}"
    if p.suffix == ".pth":
        return f"{p.parent.name}/{p.name}"
    return p.name


def compare(reports: list[Path]) -> str:
    lines = ["| 报告 | 模式 | 权重 | 图片 | boxP | boxR | boxF1 | mskP | mskR | mskF1 | mIoU | 延迟ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in reports:
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        a = next(x for x in r["per_class"] if x["cls"] == "ALL")
        m = a.get("mask")
        ms = [f"{m[k]:.3f}" for k in ("precision", "recall", "f1", "mean_iou")] if m else ["-"] * 4
        label = f"{Path(p).parent.name}/{Path(p).stem}" if Path(p).stem.startswith("eval_") else Path(p).stem
        lines.append(f"| {label} | {r.get('mode', '-')} | {weights_label(r.get('weights'))} | "
                     f"{r['images']} | {a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f} | "
                     + " | ".join(ms) + f" | {r['latency_ms_mean']:.1f} |")
    return "\n".join(lines)
