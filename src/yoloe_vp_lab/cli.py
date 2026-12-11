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
    kw = dict(imgsz=a.imgsz, conf=a.conf, iou=a.iou, half=a.half, verbose=False)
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


def cmd_eval(a) -> None:
    import cv2

    from .metrics import Evaluator, load_yolo_labels
    from .prompts import PromptSet
    from .runner import class_names, list_images, to_numpy

    model = _prepare(a)
    names = class_names(model)
    if a.classes:
        gt_names = a.classes.split(",")
    elif a.prompts:
        gt_names = PromptSet.load(a.prompts).classes
    elif a.mode == "vp":
        gt_names = names
    else:
        raise SystemExit("eval 需要 --classes 或 --prompts 来确定 GT 类别顺序")
    remap = np.full(len(names), -1, np.int64)
    for i, n in enumerate(names):
        if n in gt_names:
            remap[i] = gt_names.index(n)
    if (remap < 0).all():
        raise SystemExit(f"模型类别与 GT 类别无交集: {names[:10]}...")
    ev = Evaluator(len(gt_names), a.iou_thr)
    images = list_images(a.images)
    lat = []
    for img in images:
        h, w = cv2.imread(str(img)).shape[:2]
        t0 = time.perf_counter()
        r = model.predict(str(img), **_pred_kwargs(a))[0]
        lat.append((time.perf_counter() - t0) * 1000)
        pb, pc, pf = to_numpy(r)
        pc = remap[pc]
        keep = pc >= 0
        gb, gc = load_yolo_labels(Path(a.labels) / f"{img.stem}.txt", w, h)
        ev.update(pb[keep], pc[keep], pf[keep], gb, gc)
    rows = []
    print(f"{'class':<20}{'P':>8}{'R':>8}{'F1':>8}{'TP':>6}{'FP':>6}{'FN':>6}")
    for name, s in [*zip(gt_names, ev.stats), ("ALL", ev.total())]:
        print(f"{name:<20}{s.precision:8.3f}{s.recall:8.3f}{s.f1:8.3f}{s.tp:6d}{s.fp:6d}{s.fn:6d}")
        rows.append(dict(cls=name, precision=s.precision, recall=s.recall, f1=s.f1, tp=s.tp, fp=s.fp, fn=s.fn))
    lat_ms = np.asarray(lat[1:] or lat)
    print(f"images={len(images)} latency(ms) mean={lat_ms.mean():.1f} p95={np.percentile(lat_ms, 95):.1f}")
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        rep = dict(mode=a.mode, weights=a.weights, prompts=a.prompts, vpe=a.vpe, conf=a.conf, iou_thr=a.iou_thr,
                   images=len(images), latency_ms_mean=float(lat_ms.mean()), per_class=rows)
        Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report -> {a.report}")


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
    path = model.export(format=a.format, imgsz=a.imgsz, half=a.half, dynamic=False)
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
