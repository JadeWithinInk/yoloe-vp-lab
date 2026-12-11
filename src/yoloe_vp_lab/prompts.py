from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Reference:
    image: Path
    boxes: np.ndarray
    cls: np.ndarray


@dataclass
class PromptSet:
    classes: list[str]
    references: list[Reference] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "PromptSet":
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        classes = list(raw["classes"])
        refs = []
        for r in raw.get("references", []):
            img = Path(r["image"])
            if not img.is_absolute():
                img = (path.parent / img).resolve()
            arr = np.asarray(r["boxes"], dtype=np.float32).reshape(-1, 5)
            c = arr[:, 4].astype(np.int64)
            if len(c) and (c.min() < 0 or c.max() >= len(classes)):
                raise ValueError(f"{path}: class id out of range in {img}")
            refs.append(Reference(img, arr[:, :4], c))
        if not refs:
            raise ValueError(f"{path}: no references")
        return cls(classes, refs)

    def dump(self, path: str | Path) -> None:
        path = Path(path)
        data = {
            "classes": self.classes,
            "references": [
                {
                    "image": _rel(r.image, path.parent),
                    "boxes": [[*map(float, b), int(c)] for b, c in zip(r.boxes, r.cls)],
                }
                for r in self.references
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def classes_covered(self) -> set[int]:
        return {int(c) for r in self.references for c in r.cls}


def _rel(p: Path, base: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(base.resolve()))
    except ValueError:
        return str(Path(p).resolve())
