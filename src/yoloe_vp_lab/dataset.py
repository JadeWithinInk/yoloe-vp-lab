from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from .runner import IMG_EXTS, list_images

SPLITS = ("train", "val", "test")
IGNORED_DIRS = ("images", "labels", "auto", "review", *SPLITS)


@dataclass
class Ann:
    name: str
    poly: np.ndarray | None
    box: np.ndarray
    box_only: bool = False


@dataclass
class Sample:
    image: Path
    anns: list[Ann]
    group: str
    source: str
    labeled: bool = True
    dir_group: bool = True


@dataclass
class ReadStats:
    images: int = 0
    unlabeled: int = 0
    skipped_shapes: Counter = field(default_factory=Counter)


def _norm_box(poly: np.ndarray) -> np.ndarray:
    return np.concatenate([poly.min(0), poly.max(0)]).clip(0, 1)


def _poly_ann(name: str, pts_px, w: int, h: int) -> Ann | None:
    pts = np.asarray(pts_px, np.float64).reshape(-1, 2) / [w, h]
    if len(pts) < 3:
        return None
    pts = pts.clip(0, 1)
    return Ann(name, pts, _norm_box(pts))


def _rect_ann(name: str, x0, y0, x1, y1, w: int, h: int) -> Ann:
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    pts = (np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64) / [w, h]).clip(0, 1)
    return Ann(name, pts, _norm_box(pts), box_only=True)


def group_of(image: Path, root: Path, mode: str) -> tuple[str, bool]:
    try:
        rel = image.resolve().relative_to(root.resolve())
    except ValueError:
        rel = Path(image.name)
    parts = [p for p in rel.parts[:-1] if p not in IGNORED_DIRS]
    if not parts and "__" in rel.stem:
        parts = rel.stem.split("__")[:-1]
    if mode == "none" or not parts:
        return str(rel.with_suffix("")), False
    if mode == "top":
        return parts[0], True
    return "/".join(parts), True


def _image_size(path: Path) -> tuple[int, int]:
    im = cv2.imread(str(path))
    if im is None:
        raise ValueError(f"无法读取图片 {path}")
    return im.shape[1], im.shape[0]


def names_list(names) -> list[str]:
    if isinstance(names, dict):
        n = max(int(k) for k in names) + 1
        return [str(names.get(i, names.get(str(i), f"_unused{i}"))) for i in range(n)]
    return [str(x) for x in names]


def _yolo_names(root: Path) -> list[str] | None:
    for c in [root / "classes.txt", root / "labels" / "classes.txt"]:
        if c.exists():
            return [l.strip() for l in c.read_text(encoding="utf-8").splitlines() if l.strip()]
    y = root / "data.yaml"
    if y.exists():
        import yaml

        names = (yaml.safe_load(y.read_text(encoding="utf-8")) or {}).get("names")
        if names:
            return names_list(names)
    return None


def yolo_label_path(img: Path) -> Path:
    parts = list(img.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img.with_suffix(".txt")


def _source_images(root: Path) -> list[Path]:
    imgs = [p for p in list_images(root) if "vis" not in p.relative_to(root).parts]
    if any("images" in p.relative_to(root).parts for p in imgs):
        imgs = [p for p in imgs if "images" in p.relative_to(root).parts]
    return imgs


def read_yolo(root: Path, source_names: list[str] | None, group_by: str, stats: ReadStats) -> list[Sample]:
    names = _yolo_names(root) or source_names
    if not names:
        raise ValueError(f"{root}: 找不到 classes.txt / data.yaml，请用 --source-classes 指定该 YOLO 来源的类别 id 顺序")
    out = []
    for img in _source_images(root):
        stats.images += 1
        txt = yolo_label_path(img)
        anns = []
        if txt.exists():
            for line in txt.read_text().splitlines():
                v = line.split()
                if len(v) < 5:
                    continue
                c, xs = int(float(v[0])), np.asarray(v[1:], np.float64)
                if c >= len(names):
                    stats.skipped_shapes[f"class_id_{c}_out_of_range"] += 1
                    continue
                if len(xs) == 4:
                    cx, cy, bw, bh = xs
                    anns.append(_rect_ann(names[c], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, 1, 1))
                else:
                    a = _poly_ann(names[c], xs[: len(xs) // 2 * 2], 1, 1)
                    if a:
                        anns.append(a)
        else:
            stats.unlabeled += 1
        g, dg = group_of(img, root, group_by)
        out.append(Sample(img, anns, g, str(root), txt.exists(), dg))
    return out


def _json_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() == ".json" and p.is_file())


def _load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def _find_image(js: Path, image_path: str | None) -> Path | None:
    if image_path:
        rel = image_path.replace("\\", "/") if "\\" in image_path else image_path
        for cand in (js.parent / rel, js.parent / PureWindowsPath(image_path).name):
            if cand.is_file():
                return cand
    lower = _dir_images(js.parent)
    for name in ([PureWindowsPath(image_path).name.lower()] if image_path else []) + \
                [js.stem.lower() + e for e in IMG_EXTS]:
        if name in lower:
            return lower[name]
    return None


@lru_cache(maxsize=256)
def _dir_images(d: Path) -> dict[str, Path]:
    return {p.name.lower(): p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS}


def _merge(parts: list[np.ndarray]) -> np.ndarray:
    from ultralytics.data.converter import merge_multi_segment

    if len(parts) == 1:
        return parts[0]
    return np.concatenate(merge_multi_segment([p.reshape(-1).tolist() for p in parts]), 0).reshape(-1, 2)


def read_labelme(root: Path, group_by: str, stats: ReadStats) -> list[Sample]:
    out, paired = [], set()
    for js in _json_files(root):
        d = _load_json(js)
        if not isinstance(d, dict) or "shapes" not in d:
            continue
        img = _find_image(js, d.get("imagePath"))
        if img is None:
            stats.skipped_shapes["missing_image"] += 1
            continue
        paired.add(img.resolve())
        w, h = d.get("imageWidth"), d.get("imageHeight")
        if not w or not h:
            w, h = _image_size(img)
        anns, groups = [], defaultdict(list)
        for s in d["shapes"]:
            st, pts, name = s.get("shape_type") or "polygon", s.get("points", []), str(s.get("label", "")).strip()
            gid = s.get("group_id")
            if st in ("polygon", "rotation") and len(pts) >= 3:
                if gid is not None:
                    groups[(name, gid)].append(np.asarray(pts, np.float64))
                    continue
                a = _poly_ann(name, pts, w, h)
            elif st == "rectangle" and len(pts) >= 2:
                (x0, y0), (x1, y1) = pts[0], pts[2] if len(pts) == 4 else pts[1]
                a = _rect_ann(name, x0, y0, x1, y1, w, h)
            else:
                a = None
            if a is None:
                stats.skipped_shapes[st] += 1
            else:
                anns.append(a)
        for (name, _), parts in groups.items():
            a = _poly_ann(name, _merge(parts), w, h)
            if a:
                anns.append(a)
                if len(parts) > 1:
                    stats.skipped_shapes["group_id_merged"] += len(parts) - 1
        stats.images += 1
        g, dg = group_of(img, root, group_by)
        out.append(Sample(img, anns, g, str(root), True, dg))
    for img in list_images(root):
        if img.resolve() not in paired and "vis" not in img.relative_to(root).parts:
            stats.images += 1
            stats.unlabeled += 1
            g, dg = group_of(img, root, group_by)
            out.append(Sample(img, [], g, str(root), False, dg))
    return out


def _rle_decode(seg: dict, h: int, w: int) -> np.ndarray | None:
    counts = seg.get("counts")
    if isinstance(counts, list):
        flat = np.zeros(h * w, np.uint8)
        pos, val = 0, 0
        for c in counts:
            flat[pos: pos + c] = val
            pos, val = pos + c, 1 - val
        return flat.reshape(w, h).T
    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        return None
    return mask_utils.decode(seg)


def _contours(mask: np.ndarray) -> list[np.ndarray]:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(np.float64) for c in cs if len(c) >= 3]


def _coco_root(js: Path, d: dict, image_root: Path | None) -> Path:
    cands = [image_root] if image_root else [js.parent, js.parent.parent, js.parent / "images",
                                             js.parent.parent / "images"]
    probe = [im["file_name"] for im in d["images"][:20]]
    for c in cands:
        if c and any((c / f).is_file() for f in probe):
            return c
    return cands[0]


def read_coco(js: Path, image_root: Path | None, group_by: str, stats: ReadStats) -> list[Sample]:
    d = json.loads(js.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    root = _coco_root(js, d, image_root)
    by_img = defaultdict(list)
    for a in d.get("annotations", []):
        by_img[a["image_id"]].append(a)
    out = []
    for im in d["images"]:
        img = root / im["file_name"]
        if not img.is_file():
            stats.skipped_shapes["missing_image"] += 1
            continue
        w, h = im.get("width"), im.get("height")
        if not w or not h:
            w, h = _image_size(img)
        anns = []
        for a in by_img.get(im["id"], []):
            if a.get("iscrowd"):
                stats.skipped_shapes["iscrowd"] += 1
                continue
            name, seg = cats[a["category_id"]], a.get("segmentation")
            ann = None
            if isinstance(seg, list) and seg:
                parts = [np.asarray(s, np.float64).reshape(-1, 2) for s in seg if len(s) >= 6]
                if parts:
                    ann = _poly_ann(name, _merge(parts), w, h)
            elif isinstance(seg, dict):
                m = _rle_decode(seg, h, w)
                if m is None:
                    stats.skipped_shapes["rle_need_pycocotools"] += 1
                else:
                    cs = _contours(m)
                    ann = _poly_ann(name, _merge(cs), w, h) if cs else None
            if ann is None and a.get("bbox"):
                x, y, bw, bh = a["bbox"]
                ann = _rect_ann(name, x, y, x + bw, y + bh, w, h)
            if ann:
                anns.append(ann)
        stats.images += 1
        g, dg = group_of(img, root, group_by)
        out.append(Sample(img, anns, g, str(js), True, dg))
    if d["images"] and not out:
        raise ValueError(f"{js}: 所有图片都找不到（已尝试 {root}），请检查 file_name 或用 --image-root")
    return out


def _has_yolo_txt(path: Path) -> bool:
    for p in path.rglob("*.txt"):
        if p.name != "classes.txt":
            return True
    return False


def detect_format(path: Path) -> str:
    if path.is_file() and path.suffix.lower() == ".json":
        return "coco"
    if not path.is_dir():
        raise ValueError(f"{path} 不是目录或 COCO json")
    if _has_yolo_txt(path):
        return "yolo"
    for js in _json_files(path):
        d = _load_json(js)
        if isinstance(d, dict) and "shapes" in d:
            return "labelme"
        if isinstance(d, dict) and "annotations" in d and "categories" in d:
            return "coco"
    return "yolo"


def _coco_jsons(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    out = []
    for js in _json_files(path):
        d = _load_json(js)
        if isinstance(d, dict) and "annotations" in d and "categories" in d:
            out.append(js)
    if not out:
        raise ValueError(f"{path} 下没有 COCO json")
    return out


def read_source(spec: str, fmt: str, source_names: list[str] | None, group_by: str, stats: ReadStats,
                image_root: str | None = None) -> list[Sample]:
    path = Path(spec)
    fmt = detect_format(path) if fmt == "auto" else fmt
    if fmt == "yolo":
        return read_yolo(path, source_names, group_by, stats)
    if fmt == "labelme":
        return read_labelme(path, group_by, stats)
    if fmt == "coco":
        ir = Path(image_root) if image_root else None
        return [s for js in _coco_jsons(path) for s in read_coco(js, ir, group_by, stats)]
    raise ValueError(f"未知格式 {fmt}")


def parse_map(spec: str | None) -> dict[str, str]:
    out = {}
    for kv in (spec or "").split(","):
        if ":" in kv:
            k, v = kv.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def apply_classes(samples: list[Sample], classes: list[str] | None, mapping: dict[str, str],
                  drop_unknown: bool) -> tuple[list[str], Counter]:
    seen: list[str] = []
    dropped: Counter = Counter()
    for s in samples:
        for a in s.anns:
            a.name = mapping.get(a.name, a.name)
            if a.name not in seen:
                seen.append(a.name)
    names = classes or sorted(seen)
    unknown = [n for n in seen if n not in names]
    if unknown and not drop_unknown:
        raise ValueError(f"标注中有未在 --classes 中的类别: {unknown}（用 --map 映射或加 --drop-unknown）")
    for s in samples:
        keep = []
        for a in s.anns:
            if a.name in names:
                keep.append(a)
            else:
                dropped[a.name] += 1
        s.anns = keep
    return names, dropped


def file_hash(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_groups(samples: list[Sample], val: float, seed: int) -> tuple[dict[str, list[Sample]], list[str]]:
    warns: list[str] = []
    if not 0 < val < 1:
        raise ValueError("--val 需要在 (0, 1) 之间；val 用于选最优权重，不能用测试集代替")
    groups = defaultdict(list)
    for s in samples:
        groups[s.group].append(s)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    total = len(samples)
    target = max(1, round(total * val))
    if len(keys) < 2:
        warns.append(f"只有 {len(keys)} 个分组，退化为按图片随机切分，相邻帧可能同时出现在 train 和 val")
        idx = list(range(total))
        random.Random(seed).shuffle(idx)
        vset = set(idx[:target])
        return {"train": [s for i, s in enumerate(samples) if i not in vset],
                "val": [s for i, s in enumerate(samples) if i in vset]}, warns
    val_keys, n_val = [], 0
    for k in keys:
        if n_val < target and n_val + len(groups[k]) <= target * 1.5:
            val_keys.append(k)
            n_val += len(groups[k])
    if not val_keys:
        k = min(keys, key=lambda k: abs(len(groups[k]) - target))
        val_keys, n_val = [k], len(groups[k])
    if n_val >= total:
        raise ValueError("分组切分后 train 为空，请增加分组或改用 --group-by parent/none")
    frac = n_val / total
    if abs(frac - val) > max(0.1, val * 0.5):
        warns.append(f"按分组切分后 val 实际占比 {frac:.0%}（目标 {val:.0%}），分组过少或大小悬殊")
    vk = set(val_keys)
    return {"train": [s for k in keys if k not in vk for s in groups[k]],
            "val": [s for k in keys if k in vk for s in groups[k]]}, warns


def format_ann(a: Ann, cls: int, box_as_poly: bool) -> str:
    if a.poly is not None and (not a.box_only or box_as_poly):
        coords = a.poly.reshape(-1)
    else:
        coords = np.array([(a.box[0] + a.box[2]) / 2, (a.box[1] + a.box[3]) / 2,
                           a.box[2] - a.box[0], a.box[3] - a.box[1]])
    return f"{cls} " + " ".join(f"{v:.6f}" for v in coords)


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def write_dataset(splits: dict[str, list[Sample]], names: list[str], out: Path, copy: bool) -> dict:
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} 已存在且非空")
    if not splits.get("train") or not splits.get("val"):
        raise ValueError("train 和 val 都不能为空")
    idx = {n: i for i, n in enumerate(names)}
    seen: set[str] = set()
    stats = {}
    for split, samples in splits.items():
        if not samples:
            continue
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        inst, neg, box_only = Counter(), 0, 0
        for s in samples:
            stem = _safe(f"{s.group}__{s.image.stem}") if s.dir_group else _safe(s.image.stem)
            base, k = stem, 1
            while stem in seen:
                stem, k = f"{base}_{k}", k + 1
            seen.add(stem)
            dst = out / "images" / split / f"{stem}{s.image.suffix.lower()}"
            if copy:
                shutil.copy2(s.image, dst)
            else:
                os.symlink(s.image.resolve(), dst)
            lines = [format_ann(a, idx[a.name], box_as_poly=split != "test") for a in s.anns]
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            inst.update(a.name for a in s.anns)
            neg += not s.anns
            box_only += sum(a.box_only for a in s.anns)
        stats[split] = dict(images=len(samples), negatives=neg, instances=dict(inst), box_only=box_only,
                            groups=len({s.group for s in samples}))
    yaml_lines = [f"path: {json.dumps(str(out.resolve()), ensure_ascii=False)}"]
    for split in SPLITS:
        if splits.get(split):
            yaml_lines.append(f"{split}: images/{split}")
    yaml_lines += ["names:", *[f"  {i}: {json.dumps(n, ensure_ascii=False)}" for i, n in enumerate(names)]]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (out / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return stats
