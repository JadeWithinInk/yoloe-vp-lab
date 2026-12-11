from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=["vp", "text", "pf"], default="vp")
    p.add_argument("--weights", help="默认 vp/text: yoloe-11s-seg.pt, pf: yoloe-11s-seg-pf.pt")
    p.add_argument("--prompts", help="视觉提示 JSON（vp 模式），text 模式下取其中的类别名")
    p.add_argument("--vpe", help="已保存的视觉提示嵌入 .npz（vp 模式）")
    p.add_argument("--classes", help="逗号分隔类别名（text 模式 / eval 的类别映射）")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--device", default=None)
    p.add_argument("--half", action="store_true")


def _prepare(a):
    from .runner import prepare

    classes = a.classes.split(",") if a.classes else None
    return prepare(a.mode, a.weights, a.prompts, a.vpe, classes, a.imgsz, a.device)


def _pred_kwargs(a) -> dict:
    kw = dict(imgsz=a.imgsz, conf=a.conf, iou=a.iou, verbose=False)
    if a.half:
        kw["quantize"] = 16
    if a.device:
        kw["device"] = a.device
    return kw


def cmd_annotate(a) -> None:
    from .annotate import annotate
    from .runner import list_images

    images = [img for s in a.images for img in list_images(s)]
    ps = annotate(images, a.classes.split(","), Path(a.out))
    n = sum(len(r.cls) for r in ps.references)
    print(f"{a.out}: {len(ps.references)} 张参考图, {n} 个框")


def cmd_embed(a) -> None:
    a.mode = "vp"
    model = _prepare(a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out = model.save_prompt_embeddings(a.out)
    print(f"saved {out}")


def cmd_predict(a) -> None:
    from .runner import list_images

    model = _prepare(a)
    out = Path(a.save)
    out.mkdir(parents=True, exist_ok=True)
    for img in list_images(a.source):
        r = model.predict(str(img), **_pred_kwargs(a))[0]
        r.save(filename=str(out / img.name))
        print(f"{img.name}: {len(r.boxes)} det")
    print(f"结果保存在 {out}")


def _target_names(a, names: list[str]) -> list[str]:
    from .prompts import PromptSet

    if a.classes:
        return a.classes.split(",")
    if a.prompts:
        return PromptSet.load(a.prompts).classes
    if a.mode != "pf":
        return names
    raise SystemExit("pf 模式需要 --classes 指定要保留的类别")


def _remap(names: list[str], targets: list[str]) -> np.ndarray:
    remap = np.full(len(names), -1, np.int64)
    for i, n in enumerate(names):
        if n in targets:
            remap[i] = targets.index(n)
    if (remap < 0).all():
        raise SystemExit(f"模型类别与目标类别无交集: {names[:10]}...")
    return remap


def _pred_masks(r, h: int, w: int):
    if r.masks is None:
        return None
    m = r.masks.data.cpu().numpy()
    if m.shape[1:] != (h, w):
        import cv2

        m = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST) for x in m]) if len(m) else m.reshape(0, h, w)
    return m.astype(bool)


def cmd_eval(a) -> None:
    import cv2

    from .metrics import Evaluator, load_labels
    from .runner import class_names, list_images, to_numpy

    model = _prepare(a)
    gt_names = _target_names(a, class_names(model))
    remap = _remap(class_names(model), gt_names)
    ev = Evaluator(len(gt_names), a.iou_thr)
    images = list_images(a.images)
    kw = dict(_pred_kwargs(a), retina_masks=True)
    lat = []
    for img in images:
        h, w = cv2.imread(str(img)).shape[:2]
        t0 = time.perf_counter()
        r = model.predict(str(img), **kw)[0]
        lat.append((time.perf_counter() - t0) * 1000)
        pb, pc, pf = to_numpy(r)
        pc = remap[pc]
        keep = pc >= 0
        gt = load_labels(Path(a.labels) / f"{img.stem}.txt", w, h)
        pm = _pred_masks(r, h, w)
        use_mask = pm is not None and (gt.has_masks or len(gt.cls) == 0)
        ev.update(pb[keep], pc[keep], pf[keep], gt.boxes, gt.cls,
                  pm[keep] if use_mask else None, gt.masks(h, w) if use_mask else None)
    rows = []
    has_mask = ev.mask_images > 0
    head = f"{'class':<20}{'boxP':>7}{'boxR':>7}{'boxF1':>7}"
    if has_mask:
        head += f"{'mskP':>7}{'mskR':>7}{'mskF1':>7}{'mIoU':>7}"
    print(head + f"{'TP':>6}{'FP':>6}{'FN':>6}")
    for name, s, m in [*zip(gt_names, ev.stats, ev.mask_stats), ("ALL", ev.total(), ev.mask_total())]:
        line = f"{name:<20}{s.precision:7.3f}{s.recall:7.3f}{s.f1:7.3f}"
        row = dict(cls=name, precision=s.precision, recall=s.recall, f1=s.f1, tp=s.tp, fp=s.fp, fn=s.fn)
        if has_mask:
            line += f"{m.precision:7.3f}{m.recall:7.3f}{m.f1:7.3f}{m.mean_iou:7.3f}"
            row["mask"] = dict(precision=m.precision, recall=m.recall, f1=m.f1, mean_iou=m.mean_iou,
                               tp=m.tp, fp=m.fp, fn=m.fn)
        print(line + f"{s.tp:6d}{s.fp:6d}{s.fn:6d}")
        rows.append(row)
    lat_ms = np.asarray(lat[1:] or lat)
    print(f"images={len(images)} mask_images={ev.mask_images} "
          f"latency(ms) mean={lat_ms.mean():.1f} p95={np.percentile(lat_ms, 95):.1f}")
    if has_mask:
        print("mIoU = 按 mask IoU 匹配成功的实例的平均 mask IoU；只统计 GT 为多边形标签的图片")
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        rep = dict(mode=a.mode, weights=a.weights, prompts=a.prompts, vpe=a.vpe, conf=a.conf, iou_thr=a.iou_thr,
                   images=len(images), mask_images=ev.mask_images, latency_ms_mean=float(lat_ms.mean()),
                   per_class=rows)
        Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report -> {a.report}")


def cmd_autolabel(a) -> None:
    from .autolabel import Writer, choose_bucket, extract, unique_stem
    from .runner import class_names, list_images

    if not 0 < a.low <= a.high <= 1:
        raise SystemExit("需要 0 < --low <= --high <= 1")
    model = _prepare(a)
    names = _target_names(a, class_names(model))
    remap = _remap(class_names(model), names)
    out = Path(a.out)
    writer = Writer(out, names, symlink=a.symlink, vis=a.vis)
    kw = dict(_pred_kwargs(a), conf=a.low)
    root, seen = Path(a.source), set()
    images = list_images(a.source)
    for k, img in enumerate(images, 1):
        r = model.predict(str(img), **kw)[0]
        dets = extract(r, remap, a.simplify)
        bucket = choose_bucket([d.conf for d in dets], a.high, a.empty)
        writer.add(img, unique_stem(img, root, seen), bucket, dets, r.plot() if a.vis else None)
        if k % 50 == 0 or k == len(images):
            print(f"[{k}/{len(images)}]")
    s = writer.finish(dict(mode=a.mode, weights=a.weights, prompts=a.prompts, vpe=a.vpe,
                           low=a.low, high=a.high, empty=a.empty, classes=names))
    print(f"images={s['images']} buckets={s['buckets']} instances={s['instances']}")
    print(f"auto/   全部实例置信度 >= {a.high}，可直接用于训练（建议抽查）")
    print(f"review/ 含 [{a.low}, {a.high}) 的实例或无检测，需人工复核")
    print(f"输出: {out}  (data.yaml / classes.txt / summary.json)")


def cmd_bench(a) -> None:
    import cv2

    from .runner import list_images

    model = _prepare(a)
    imgs = [cv2.imread(str(p)) for p in list_images(a.source)[: a.n]]
    kw = _pred_kwargs(a)
    for im in imgs[: a.warmup] or imgs[:1]:
        model.predict(im, **kw)
    lat = []
    for i in range(a.n):
        im = imgs[i % len(imgs)]
        t0 = time.perf_counter()
        model.predict(im, **kw)
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.asarray(lat)
    print(f"mode={a.mode} n={a.n} mean={lat.mean():.2f}ms p50={np.percentile(lat, 50):.2f}ms "
          f"p95={np.percentile(lat, 95):.2f}ms fps={1000 / lat.mean():.1f}")


def cmd_export(a) -> None:
    model = _prepare(a)
    kw = {"quantize": 16} if a.half else {}
    path = model.export(format=a.format, imgsz=a.imgsz, dynamic=False, **kw)
    print(f"exported {path}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser("yvl", description="YOLOE + Visual Prompt 验证工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("annotate", help="在参考图上框选目标，生成视觉提示 JSON")
    p.add_argument("images", nargs="+")
    p.add_argument("--classes", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_annotate)

    p = sub.add_parser("embed", help="由视觉提示 JSON 生成并保存嵌入 .npz")
    _add_model_args(p)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("predict", help="对图片/目录推理并保存可视化结果")
    _add_model_args(p)
    p.add_argument("--source", required=True)
    p.add_argument("--save", default="runs/predict")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("eval", help="在带 YOLO 标签的数据上统计 P/R/F1")
    _add_model_args(p)
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--iou-thr", type=float, default=0.5)
    p.add_argument("--report")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("autolabel", help="教师模型批量标注，输出 YOLO-seg 标签并按置信度分档")
    _add_model_args(p)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--low", type=float, default=0.25, help="低于此置信度的实例丢弃")
    p.add_argument("--high", type=float, default=0.6, help="所有实例 >= 此值的图片进入 auto，否则进入 review")
    p.add_argument("--empty", choices=["review", "auto", "skip"], default="review", help="无检测图片的去向")
    p.add_argument("--simplify", type=float, default=1.0, help="多边形简化容差（像素），0 关闭")
    p.add_argument("--symlink", action="store_true", help="软链接图片而非复制")
    p.add_argument("--vis", action="store_true", help="额外保存可视化图")
    p.set_defaults(func=cmd_autolabel)

    p = sub.add_parser("bench", help="推理延迟基准")
    _add_model_args(p)
    p.add_argument("--source", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("export", help="固化类别后导出 ONNX/TensorRT 等")
    _add_model_args(p)
    p.add_argument("--format", default="onnx")
    p.set_defaults(func=cmd_export)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
