from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .prompts import PromptSet

MODES = ("vp", "text", "pf", "yolo", "rfdetr")
DEFAULT_WEIGHTS = {"vp": "yoloe-11s-seg.pt", "text": "yoloe-11s-seg.pt", "pf": "yoloe-11s-seg-pf.pt"}


def load_yoloe(weights: str):
    from ultralytics import YOLOE

    return YOLOE(weights)


def _vp_predictor(model, imgsz: int, device: str | None):
    from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor, YOLOEVPSegPredictor

    cls = YOLOEVPSegPredictor if model.task == "segment" else YOLOEVPDetectPredictor
    overrides = dict(task=model.task, mode="predict", save=False, batch=1, imgsz=imgsz, verbose=False)
    if device:
        overrides["device"] = device
    return cls(overrides=overrides)


@torch.no_grad()
def build_visual_embeddings(model, prompts: PromptSet, imgsz: int = 640, device: str | None = None) -> torch.Tensor:
    predictor = _vp_predictor(model, imgsz, device)
    acc: torch.Tensor | None = None
    count = torch.zeros(len(prompts.classes))
    for ref in prompts.references:
        if len(ref.cls) == 0:
            continue
        uniq = np.unique(ref.cls)
        local = np.searchsorted(uniq, ref.cls)
        predictor.set_prompts({"bboxes": ref.boxes.copy(), "cls": local})
        predictor.setup_model(model=model.model, verbose=False)
        vpe = predictor.get_vpe(str(ref.image))[0].float()
        if acc is None:
            acc = torch.zeros(len(prompts.classes), vpe.shape[-1], device=vpe.device)
        for j, c in enumerate(uniq):
            acc[c] += F.normalize(vpe[j], dim=-1)
            count[c] += 1
    missing = [prompts.classes[i] for i in range(len(prompts.classes)) if count[i] == 0]
    if missing:
        raise ValueError(f"no reference boxes for classes: {missing}")
    emb = acc / count.to(acc.device)[:, None]
    return F.normalize(emb, dim=-1)[None]


def prepare(
    mode: str,
    weights: str | None = None,
    prompts: str | None = None,
    vpe: str | None = None,
    classes: list[str] | None = None,
    imgsz: int = 640,
    device: str | None = None,
):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "rfdetr":
        if not weights:
            raise ValueError("rfdetr 模式需要 --weights（训练输出的 checkpoint_best_total.pth）")
        from .rfdetr_backend import RFDETRModel

        return RFDETRModel(weights, device)
    if mode == "yolo":
        if not weights:
            raise ValueError("yolo 模式需要 --weights（学生模型 best.pt / onnx / engine）")
        from ultralytics import YOLO

        return YOLO(weights)
    model = load_yoloe(weights or DEFAULT_WEIGHTS[mode])
    if mode == "vp":
        if vpe:
            model.load_prompt_embeddings(vpe)
        elif prompts:
            ps = PromptSet.load(prompts)
            emb = build_visual_embeddings(model, ps, imgsz, device)
            model.set_classes(ps.classes, emb)
        else:
            raise ValueError("vp mode needs --prompts or --vpe")
    elif mode == "text":
        if not classes and prompts:
            classes = PromptSet.load(prompts).classes
        if not classes:
            raise ValueError("text mode needs --classes or --prompts")
        model.set_classes(classes)
    return model


def class_names(model) -> list[str]:
    names = model.names
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def to_numpy(result):
    b = result.boxes
    if b is None or len(b) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64), np.zeros(0, np.float32)
    return b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(np.int64), b.conf.cpu().numpy()


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(source: str | Path) -> list[Path]:
    p = Path(source)
    if p.is_file():
        return [p]
    return sorted(x for x in p.rglob("*") if x.suffix.lower() in IMG_EXTS)
