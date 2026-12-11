from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch

VARIANTS = {
    "rfdetr-seg-nano": "RFDETRSegNano",
    "rfdetr-seg-small": "RFDETRSegSmall",
    "rfdetr-seg-medium": "RFDETRSegMedium",
    "rfdetr-seg-large": "RFDETRSegLarge",
}
BEST = "checkpoint_best_total.pth"


def is_rfdetr(model: str) -> bool:
    return model in VARIANTS or Path(model).suffix == ".pth"


def _import():
    try:
        import rfdetr
    except ImportError as e:
        raise SystemExit('需要安装 RF-DETR：uv pip install -e ".[rfdetr]"（见 README 的 OpenCV 说明）') from e
    return rfdetr


def valid_resolution(model_cls, imgsz: int) -> int:
    cfg = model_cls._model_config_class()
    step = cfg.patch_size * cfg.num_windows
    res = max(step, round(imgsz / step) * step)
    if res != imgsz:
        warnings.warn(f"RF-DETR 分辨率需为 {step} 的倍数，--imgsz {imgsz} 调整为 {res}", stacklevel=2)
    return res


def train_rfdetr(data: str, model: str, run_dir: Path, epochs: int, imgsz: int | None, batch: int,
                 patience: int, seed: int, device: str | None, resume: bool, overrides: dict) -> tuple[dict, Path]:
    _check_yaml_dir(data)
    rfdetr = _import()
    if model in VARIANTS:
        cls = getattr(rfdetr, VARIANTS[model])
        m = cls()
    else:
        m = rfdetr.from_checkpoint(model)
        cls = type(m)
    run_dir.mkdir(parents=True, exist_ok=False)
    bs = max(1, int(batch))
    kw = dict(dataset_dir=str(Path(data).resolve().parent), dataset_file="yolo", output_dir=str(run_dir),
              epochs=epochs, batch_size=bs, grad_accum_steps=max(1, 16 // bs), seed=seed,
              early_stopping=patience > 0, early_stopping_patience=max(patience, 1),
              tensorboard=False, progress_bar=None)
    if imgsz:
        kw["resolution"] = valid_resolution(cls, imgsz)
    if device:
        kw["device"] = device if not device.isdigit() else f"cuda:{device}"
    kw.update(overrides)
    m.train(**kw)
    if not (run_dir / BEST).exists():
        raise SystemExit(f"RF-DETR 训练结束但没有找到 {run_dir / BEST}")
    return kw, run_dir / BEST


def _check_yaml_dir(data: str) -> None:
    p = Path(data).resolve()
    if p.name not in ("data.yaml", "data.yml"):
        raise SystemExit(f"RF-DETR 只读取数据集目录下的 data.yaml，请用 yvl dataset 生成的 data.yaml，而不是 {p.name}")


class RFDETRModel:
    task = "segment"

    def __init__(self, ckpt: str, device: str | None = None):
        rfdetr = _import()
        kw = {"device": device if not str(device).isdigit() else f"cuda:{device}"} if device else {}
        self.m = rfdetr.from_checkpoint(ckpt, **kw)
        self.ckpt = ckpt
        self.names = {i: n for i, n in enumerate(self.m.class_names)}
        self._name_to_id = {n: i for i, n in self.names.items()}
        self._runner = self.m
        self.resolution = self.m.model_config.resolution

    def optimize(self, half: bool = False) -> None:
        self._runner = self.m.inference(compile=True, batch_size=1, dtype=torch.float16 if half else torch.float32)

    def _detections(self, bgr: np.ndarray, conf: float):
        return self._runner.predict(np.ascontiguousarray(bgr[..., ::-1]), threshold=conf, include_source_image=False)

    def predict(self, source, conf: float = 0.25, **_):
        from ultralytics.engine.results import Results

        if isinstance(source, (str, Path)):
            path, img = str(source), cv2.imread(str(source))
            if img is None:
                raise ValueError(f"无法读取图片 {source}")
        else:
            path, img = "image.jpg", source
        det = self._detections(img, conf)
        names = det.data.get("class_name")
        if names is None:
            names = [self.names.get(int(c), "") for c in det.class_id]
        cls = np.array([self._name_to_id.get(str(n), -1) for n in names], np.int64)
        keep = cls >= 0
        h, w = img.shape[:2]
        n = int(keep.sum())
        boxes = torch.zeros((n, 6), dtype=torch.float32)
        if n:
            boxes[:, :4] = torch.from_numpy(np.asarray(det.xyxy, np.float32)[keep])
            boxes[:, 4] = torch.from_numpy(np.asarray(det.confidence, np.float32)[keep])
            boxes[:, 5] = torch.from_numpy(cls[keep].astype(np.float32))
        masks = None
        if det.mask is not None:
            masks = torch.from_numpy(np.asarray(det.mask)[keep]).to(torch.uint8) if n else torch.zeros((0, h, w), dtype=torch.uint8)
        return [Results(img, path=path, names=self.names, boxes=boxes, masks=masks)]

    def export(self, format: str = "onnx", imgsz: int | None = None, quantize=None, **_):
        out = Path(self.ckpt).parent / "export"
        self.m.export(output_dir=str(out), format=format, fp16=quantize == 16, verbose=False)
        return out


def write_meta(run_dir: Path, model: str, args: dict, env: dict, minutes: float, data: str) -> None:
    meta = dict(arch="rfdetr", model=model, args=args, env=env, train_minutes=minutes, best=str(run_dir / BEST))
    ds_json = Path(data).resolve().parent / "dataset.json"
    if ds_json.exists():
        meta["dataset"] = json.loads(ds_json.read_text(encoding="utf-8"))
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def timed(fn, *a, **kw):
    t0 = time.time()
    out = fn(*a, **kw)
    return out, round((time.time() - t0) / 60, 2)
