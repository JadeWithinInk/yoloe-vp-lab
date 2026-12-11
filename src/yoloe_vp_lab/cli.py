from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=["vp", "text", "pf", "yolo", "rfdetr"], default="vp",
                   help="vp/text/pf 为 YOLOE 教师模型；yolo / rfdetr 为训练好的学生模型（需 --weights）")
    p.add_argument("--weights", help="默认 vp/text: yoloe-11s-seg.pt, pf: yoloe-11s-seg-pf.pt")
    p.add_argument("--prompts", help="视觉提示 JSON（vp 模式），text 模式下取其中的类别名")
    p.add_argument("--vpe", help="已保存的视觉提示嵌入 .npz（vp 模式）")
    p.add_argument("--classes", help="逗号分隔类别名（text 模式 / 评估和标注的类别映射）")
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


def _target_names(a, names: list[str], fallback: list[str] | None = None) -> list[str]:
    from .prompts import PromptSet

    if a.classes:
        return a.classes.split(",")
    if a.prompts:
        return PromptSet.load(a.prompts).classes
    if fallback:
        return fallback
    if a.mode != "pf":
        return names
    raise SystemExit("pf 模式需要 --classes 指定要保留的类别")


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
    from .evaluate import evaluate, print_report, resolve_split, save_report
    from .runner import class_names

    yaml_names = None
    if a.data:
        images, labels, yaml_names = resolve_split(a.data, a.split)
    elif a.images and a.labels:
        images, labels = Path(a.images), Path(a.labels)
    else:
        raise SystemExit("eval 需要 --data（配合 --split）或 --images + --labels")
    model = _prepare(a)
    gt_names = yaml_names or _target_names(a, class_names(model))
    rep = evaluate(model, images, labels, gt_names, _pred_kwargs(a), a.iou_thr)
    from .runner import DEFAULT_WEIGHTS

    rep = dict(mode=a.mode, weights=a.weights or DEFAULT_WEIGHTS.get(a.mode), prompts=a.prompts, vpe=a.vpe,
               conf=a.conf, images_dir=str(images), **rep)
    print_report(rep)
    if a.report:
        save_report(rep, a.report)
        print(f"report -> {a.report}")


def cmd_autolabel(a) -> None:
    from .autolabel import Writer, choose_bucket, extract, unique_stem
    from .evaluate import remap_classes
    from .runner import class_names, list_images

    if not 0 < a.low <= a.high <= 1:
        raise SystemExit("需要 0 < --low <= --high <= 1")
    model = _prepare(a)
    names = _target_names(a, class_names(model))
    remap = remap_classes(class_names(model), names)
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


def cmd_dataset(a) -> None:
    from .dataset import (ReadStats, apply_classes, file_hash, parse_map, read_source, split_groups,
                          write_dataset)

    out = Path(a.out)
    rs, ts = ReadStats(), ReadStats()
    classes = a.classes.split(",") if a.classes else None
    src_names = a.source_classes.split(",") if a.source_classes else None

    def read(srcs, st):
        return [s for src in srcs or [] for s in read_source(src, a.format, src_names, a.group_by, st, a.image_root)]

    pool, test = read(a.source, rs), read(a.test_source, ts)
    names, dropped = apply_classes(pool + test, classes, parse_map(a.map), a.drop_unknown)

    def filt(samples):
        keep, n_ex, n_unl = [], 0, 0
        for s in samples:
            if any(pat in str(s.image) for pat in a.exclude or []):
                n_ex += 1
            elif not s.labeled and a.unlabeled == "skip":
                n_unl += 1
            else:
                keep.append(s)
        return keep, n_ex, n_unl

    pool, ex_pool, unl_pool = filt(pool)
    test, ex_test, unl_test = filt(test)

    def dedup(samples, taken):
        kept: dict[str, int] = {}
        out_, dups = [], 0
        for s in samples:
            h = file_hash(s.image)
            if h in taken:
                continue
            if h in kept:
                dups += 1
                if not out_[kept[h]].anns and s.anns:
                    out_[kept[h]] = s
                continue
            kept[h] = len(out_)
            out_.append(s)
        return out_, dups, set(kept)

    test, dup_test, test_hashes = dedup(test, set())
    n_pool = len(pool)
    leak = sum(file_hash(s.image) in test_hashes for s in pool)
    pool, dup_pool, _ = dedup(pool, test_hashes)
    assert len(pool) + dup_pool + leak == n_pool
    group_overlap = sorted({s.group for s in pool if s.dir_group} & {s.group for s in test if s.dir_group})

    splits, warns = split_groups(pool, a.val, a.seed)
    splits["test"] = test
    stats = write_dataset(splits, names, out, a.copy)
    info = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), classes=names, sources=a.source,
                test_sources=a.test_source or [], format=a.format, group_by=a.group_by, val=a.val, seed=a.seed,
                class_map=parse_map(a.map), splits=stats, dropped_classes=dict(dropped),
                skipped_shapes=dict(rs.skipped_shapes + ts.skipped_shapes),
                excluded=ex_pool + ex_test, unlabeled_skipped=unl_pool + unl_test,
                duplicates_removed=dup_pool + dup_test, test_leak_removed=leak,
                group_overlap_with_test=group_overlap, warnings=warns)
    (out / "dataset.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"classes={names}")
    for k, v in stats.items():
        print(f"{k:<6} images={v['images']:<6} groups={v['groups']:<5} negatives={v['negatives']:<5} "
              f"box_only={v['box_only']:<5} instances={v['instances']}")
    for w in warns:
        print(f"⚠ {w}")
    if info["skipped_shapes"]:
        print(f"跳过/合并的标注: {info['skipped_shapes']}")
    if dropped:
        print(f"丢弃的类别: {dict(dropped)}")
    if unl_pool + unl_test:
        print(f"无标注文件的图片已跳过: {unl_pool + unl_test}（确认是负样本时用 --unlabeled negative）")
    if dup_pool + dup_test or leak:
        print(f"去重: 重复图片 {dup_pool + dup_test} 张，与测试集重复（已从训练池移除）{leak} 张")
    if any(v["box_only"] for k, v in stats.items() if k != "test"):
        print("⚠ train/val 中有矩形框标注，已写成矩形多边形以保持分割训练可用，但学生模型会学到矩形 mask")
    if stats.get("test", {}).get("box_only"):
        print("test 中的矩形框标注按框写出，含矩形框的图片只统计框指标，不计入 mask 指标")
    if group_overlap:
        print(f"⚠ 训练池与测试集存在同名分组 {group_overlap[:5]}，请确认测试集与训练数据不是同一批次")
    if not stats.get("test"):
        print("⚠ 未提供 --test-source：训练后只能在 val 上评估，而 val 参与了最优权重选择，结果偏乐观")
    print(f"输出: {out}/data.yaml")


def cmd_train(a) -> None:
    from .evaluate import evaluate, print_report, resolve_split, save_report
    from .runner import prepare
    from .train import parse_overrides, train_student

    from .rfdetr_backend import is_rfdetr

    arch = "rfdetr" if is_rfdetr(a.model) else "yolo"
    imgsz = a.imgsz or (None if arch == "rfdetr" else 640)
    batch = int(a.batch) if float(a.batch).is_integer() else a.batch
    run_dir, best = train_student(a.data, a.model, a.project, a.name, a.epochs, imgsz, batch, a.patience, a.seed,
                                  a.device, a.resume, parse_overrides(a.set))
    print(f"训练完成: {run_dir}  权重: {best}")
    if a.no_eval:
        return
    import yaml

    d = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))
    split = a.eval_split or ("test" if d.get("test") else "val")
    if split == "val":
        print("⚠ 在 val 上评估：val 参与了最优权重选择，结果偏乐观；正式结论请用独立测试集")
    images, labels, names = resolve_split(a.data, split)
    model = prepare(arch, str(best), device=a.device)
    kw = dict(imgsz=imgsz or 640, conf=a.conf, iou=0.7, verbose=False)
    if a.device:
        kw["device"] = a.device
    rep = evaluate(model, images, labels, names, kw, a.iou_thr)
    rep = dict(mode=arch, weights=str(best), conf=a.conf, split=split, images_dir=str(images), **rep)
    print_report(rep)
    save_report(rep, run_dir / f"eval_{split}.json")
    print(f"report -> {run_dir / f'eval_{split}.json'}")


def cmd_compare(a) -> None:
    from .evaluate import compare

    md = compare([Path(p) for p in a.reports])
    print(md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md + "\n", encoding="utf-8")


def cmd_bench(a) -> None:
    import cv2

    from .runner import list_images

    model = _prepare(a)
    if a.mode == "rfdetr":
        model.optimize(half=a.half)
        print("RF-DETR 使用 inference(compile=True) 优化后的预测器计时")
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

    p = sub.add_parser("eval", help="统计框 / mask 的 P/R/F1 与 mIoU")
    _add_model_args(p)
    p.add_argument("--data", help="dataset 生成的 data.yaml")
    p.add_argument("--split", default="test")
    p.add_argument("--images")
    p.add_argument("--labels")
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

    p = sub.add_parser("dataset", help="把 YOLO / COCO / LabelMe 标注整理成训练集，按分组切分 train/val，独立测试集")
    p.add_argument("--source", action="append", required=True, help="训练池来源，可重复；目录或 COCO json")
    p.add_argument("--test-source", action="append", help="独立测试集（金标准）来源，可重复，不参与训练")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["auto", "yolo", "coco", "labelme"], default="auto")
    p.add_argument("--classes", help="逗号分隔的最终类别顺序；不给则按标注中出现的类别名排序")
    p.add_argument("--source-classes", help="YOLO 来源没有 classes.txt/data.yaml 时，其类别 id 对应的名称顺序")
    p.add_argument("--image-root", help="COCO 图片根目录（默认在 json 所在目录及其上级、images/ 中查找）")
    p.add_argument("--map", help="类别重命名，如 '麻袋:sack,bag:sack'")
    p.add_argument("--drop-unknown", action="store_true", help="丢弃不在 --classes 中的类别")
    p.add_argument("--val", type=float, default=0.2)
    p.add_argument("--group-by", choices=["top", "parent", "none"], default="top",
                   help="切分时同组图片不拆开，避免同一批次/车次的相似帧同时出现在 train 和 val")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--unlabeled", choices=["skip", "negative"], default="skip",
                   help="没有标注文件的图片（YOLO 无 txt、LabelMe 无 json）：跳过或作为负样本")
    p.add_argument("--exclude", action="append", help="路径包含该子串的图片不纳入，可重复（如 review/）")
    p.add_argument("--copy", action="store_true", help="复制图片（默认软链接）")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("train", help="训练学生模型（YOLO-seg / RF-DETR-Seg），训练后自动在测试集上评估")
    p.add_argument("--data", required=True, help="dataset 生成的 data.yaml")
    p.add_argument("--model", default="yolo11s-seg.pt",
                   help="YOLO: yolo11s-seg.pt 等权重或 yaml（--resume 时为 last.pt）；"
                        "RF-DETR: rfdetr-seg-nano/small/medium/large 或已有 .pth")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=None, help="默认 YOLO 640，RF-DETR 用各尺寸原生分辨率")
    p.add_argument("--batch", type=float, default=16, help="YOLO: -1 为自动；RF-DETR: 单卡 batch，梯度累积到等效 16")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--set", action="append", help="透传 Ultralytics 训练参数，如 --set mosaic=0.5 --set degrees=10")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--eval-split", choices=["test", "val"])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou-thr", type=float, default=0.5)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("compare", help="汇总多个 eval 报告为 Markdown 表格")
    p.add_argument("reports", nargs="+")
    p.add_argument("--out")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("bench", help="推理延迟基准")
    _add_model_args(p)
    p.add_argument("--source", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("export", help="导出 ONNX/TensorRT 等（vp 模式先固化类别）")
    _add_model_args(p)
    p.add_argument("--format", default="onnx")
    p.set_defaults(func=cmd_export)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
