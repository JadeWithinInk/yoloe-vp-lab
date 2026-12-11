from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import yaml


def parse_overrides(items: list[str] | None) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set 需要 key=value 格式: {it}")
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def _git_rev() -> str | None:
    try:
        root = Path(__file__).resolve().parents[2]
        rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                        text=True).strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return None


def _env() -> dict:
    import torch
    import ultralytics

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return dict(python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__,
                gpu=gpu, git=_git_rev())


def train_student(data: str, model: str, project: str, name: str | None, epochs: int, imgsz: int, batch: float,
                  patience: int, seed: int, device: str | None, resume: bool, overrides: dict) -> Path:
    from ultralytics import YOLO

    args = dict(data=str(Path(data).resolve()), epochs=epochs, imgsz=imgsz, batch=batch, patience=patience,
                seed=seed, deterministic=True, project=str(Path(project).resolve()),
                name=name or f"{Path(model).stem}_{time.strftime('%Y%m%d_%H%M%S')}", exist_ok=False, plots=True)
    if device:
        args["device"] = device
    args.update(overrides)
    t0 = time.time()
    m = YOLO(model)
    if resume:
        m.train(resume=True)
    else:
        m.train(**args)
    run_dir = Path(m.trainer.save_dir)
    meta = dict(model=model, resume=resume, args=dict(getattr(m.trainer, "args", {}).__dict__) if resume else args,
                env=_env(), train_minutes=round((time.time() - t0) / 60, 2),
                best=str(run_dir / "weights" / "best.pt"))
    ds_json = Path(data).resolve().parent / "dataset.json"
    if ds_json.exists():
        meta["dataset"] = json.loads(ds_json.read_text(encoding="utf-8"))
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                          encoding="utf-8")
    return run_dir
