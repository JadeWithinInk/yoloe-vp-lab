import json

import cv2
import numpy as np
import pytest
import yaml

from yoloe_vp_lab.cli import main
from yoloe_vp_lab.dataset import ReadStats, apply_classes, group_of, read_source, split_groups


def _img(path, w=100, h=80, seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cv2.imwrite(str(path), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    return path


def _labelme(path, img_name, shapes, w=100, h=80):
    path.write_text(json.dumps({"imagePath": img_name, "imageWidth": w, "imageHeight": h, "shapes": shapes}))


def test_labelme_reader(tmp_path):
    root = tmp_path / "lm"
    _img(root / "s1" / "a.png")
    _labelme(root / "s1" / "a.json", "a.png", [
        {"label": "麻袋", "shape_type": "polygon", "points": [[10, 10], [50, 10], [50, 40], [10, 40]]},
        {"label": "麻袋", "shape_type": "rectangle", "points": [[60, 20], [90, 70]]},
        {"label": "x", "shape_type": "point", "points": [[1, 1]]},
    ])
    st = ReadStats()
    s = read_source(str(root), "auto", None, "top", st)
    assert len(s) == 1 and len(s[0].anns) == 2 and s[0].group == "s1"
    assert st.skipped_shapes["point"] == 1
    assert np.allclose(s[0].anns[1].box, [0.6, 0.25, 0.9, 0.875])


def test_coco_reader(tmp_path):
    root = tmp_path / "coco"
    _img(root / "imgs" / "a.jpg")
    rle = np.zeros((80, 100), np.uint8)
    rle[20:40, 30:60] = 1
    flat = rle.T.reshape(-1)
    counts, cur, n = [], 0, 0
    for v in flat:
        if v != cur:
            counts.append(n)
            cur, n = v, 0
        n += 1
    counts.append(n)
    d = {"images": [{"id": 1, "file_name": "imgs/a.jpg", "width": 100, "height": 80}],
         "categories": [{"id": 3, "name": "sack"}],
         "annotations": [
             {"image_id": 1, "category_id": 3, "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]]},
             {"image_id": 1, "category_id": 3, "segmentation": [[0, 0, 5, 0, 5, 5], [8, 8, 12, 8, 12, 12]]},
             {"image_id": 1, "category_id": 3, "segmentation": {"size": [80, 100], "counts": counts}},
             {"image_id": 1, "category_id": 3, "bbox": [50, 50, 10, 10]},
             {"image_id": 1, "category_id": 3, "iscrowd": 1, "segmentation": [[0, 0, 1, 0, 1, 1]]},
         ]}
    (root / "ann.json").write_text(json.dumps(d))
    st = ReadStats()
    s = read_source(str(root / "ann.json"), "auto", None, "top", st)
    assert len(s[0].anns) == 4
    assert np.allclose(s[0].anns[2].box, [0.3, 0.25, 0.59, 0.4875], atol=0.02)
    assert st.skipped_shapes["iscrowd"] == 1
    assert [a.box_only for a in s[0].anns] == [False, False, False, True]


def test_yolo_reader_and_map(tmp_path):
    root = tmp_path / "y"
    _img(root / "images" / "a.jpg")
    _img(root / "images" / "b.jpg", seed=1)
    (root / "labels").mkdir()
    (root / "labels" / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.3 0.1 0.3 0.3\n")
    (root / "classes.txt").write_text("bag\n麻袋\n")
    st = ReadStats()
    s = read_source(str(root), "auto", None, "top", st)
    assert len(s) == 2 and st.unlabeled == 1
    names, dropped = apply_classes(s, None, {"bag": "sack", "麻袋": "sack"}, False)
    assert names == ["sack"] and not dropped
    with pytest.raises(ValueError):
        apply_classes(s, ["other"], {}, False)


def test_group_split_no_crossing():
    from pathlib import Path

    from yoloe_vp_lab.dataset import Sample

    samples = [Sample(Path(f"/d/g{g}/{i}.jpg"), [], f"g{g}", "x") for g in range(10) for i in range(5)]
    sp, _ = split_groups(samples, 0.2, 0)
    tg, vg = {s.group for s in sp["train"]}, {s.group for s in sp["val"]}
    assert not tg & vg and len(sp["val"]) == 10
    assert group_of(Path("/r/a/b/images/x.jpg"), Path("/r"), "top") == ("a", True)
    assert group_of(Path("/r/a/b/images/x.jpg"), Path("/r"), "parent") == ("a/b", True)
    assert group_of(Path("/r/auto/images/t1__cam0__x.jpg"), Path("/r"), "top") == ("t1", True)
    assert group_of(Path("/r/review/images/x.jpg"), Path("/r"), "top") == ("review/images/x", False)


def test_dataset_cli_end_to_end(tmp_path):
    pool = tmp_path / "pool"
    for g in range(5):
        for i in range(4):
            _img(pool / f"truck{g}" / f"{i}.png", seed=g * 10 + i)
            _labelme(pool / f"truck{g}" / f"{i}.json", f"{i}.png",
                     [{"label": "麻袋", "shape_type": "polygon", "points": [[10, 10], [50, 10], [50, 40]]}])
    gold = tmp_path / "gold"
    _img(gold / "g.png", seed=99)
    _labelme(gold / "g.json", "g.png", [{"label": "sack", "shape_type": "rectangle", "points": [[1, 1], [20, 20]]}])
    leak = gold / "leak.png"
    leak.write_bytes((pool / "truck0" / "0.png").read_bytes())
    _labelme(gold / "leak.json", "leak.png", [{"label": "sack", "shape_type": "rectangle", "points": [[1, 1], [9, 9]]}])

    out = tmp_path / "ds"
    main(["dataset", "--source", str(pool), "--test-source", str(gold), "--out", str(out),
          "--classes", "sack", "--map", "麻袋:sack", "--val", "0.2"])
    info = json.loads((out / "dataset.json").read_text())
    assert info["test_leak_removed"] == 1
    sp = info["splits"]
    assert sp["test"]["images"] == 2 and sp["train"]["images"] + sp["val"]["images"] == 19
    assert sp["val"]["groups"] == 1
    d = yaml.safe_load((out / "data.yaml").read_text())
    assert d["names"] == {0: "sack"} and d["test"] == "images/test"
    lbl = next((out / "labels" / "train").glob("*.txt")).read_text().split()
    assert lbl[0] == "0" and len(lbl) == 7
    with pytest.raises(ValueError):
        main(["dataset", "--source", str(pool), "--out", str(out), "--classes", "sack", "--map", "麻袋:sack"])


def test_yolo_source_names_win_over_target_classes(tmp_path):
    root = tmp_path / "y"
    _img(root / "images" / "a.jpg")
    (root / "labels").mkdir()
    (root / "labels" / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.1 0.1\n")
    (root / "classes.txt").write_text("person\nbicycle\nbus\n")
    s = read_source(str(root), "auto", ["person", "bus"], "top", ReadStats())
    names, dropped = apply_classes(s, ["person", "bus"], {}, True)
    assert [a.name for a in s[0].anns] == ["bus"] and dropped == {"bicycle": 1}


def test_split_groups_never_swallows_train():
    from pathlib import Path

    from yoloe_vp_lab.dataset import Sample

    sizes = {"big": 800, "a": 100, "b": 100}
    samples = [Sample(Path(f"/d/{g}/{i}.jpg"), [], g, "x") for g, n in sizes.items() for i in range(n)]
    for seed in range(5):
        sp, _ = split_groups(samples, 0.2, seed)
        assert len(sp["val"]) == 200 and all(s.group != "big" for s in sp["val"])
    one = [Sample(Path(f"/d/x/{i}.jpg"), [], "x", "x") for i in range(10)]
    sp, warns = split_groups(one, 0.2, 0)
    assert len(sp["val"]) == 2 and len(sp["train"]) == 8 and warns
    with pytest.raises(ValueError):
        split_groups(one, 0, 0)


def test_labelme_with_classes_txt_backslash_groupid_unlabeled(tmp_path):
    root = tmp_path / "lm"
    _img(root / "imgs" / "a.png")
    _img(root / "imgs" / "empty.png", seed=3)
    (root / "classes.txt").write_text("sack\n")
    (root / "ann").mkdir()
    _labelme(root / "ann" / "a.json", "..\\imgs\\a.png", [
        {"label": "sack", "shape_type": "polygon", "group_id": 1, "points": [[10, 10], [30, 10], [30, 30]]},
        {"label": "sack", "shape_type": "polygon", "group_id": 1, "points": [[40, 10], [60, 10], [60, 30]]},
        {"label": "sack", "shape_type": "polygon", "points": [[70, 10], [90, 10], [90, 30]]},
    ])
    st = ReadStats()
    s = read_source(str(root), "auto", None, "top", st)
    lab = [x for x in s if x.labeled]
    assert len(lab) == 1 and len(lab[0].anns) == 2
    merged = max(lab[0].anns, key=lambda a: a.box[2] - a.box[0])
    assert np.allclose(merged.box[[0, 2]], [0.1, 0.6])
    assert st.unlabeled == 1 and [x.image.name for x in s if not x.labeled] == ["empty.png"]


def test_coco_standard_layout_and_multiple_jsons(tmp_path):
    root = tmp_path / "coco"
    _img(root / "images" / "a.jpg")
    _img(root / "images" / "b.jpg", seed=1)
    (root / "annotations").mkdir()
    for name, fn in (("train", "a.jpg"), ("val", "b.jpg")):
        d = {"images": [{"id": 1, "file_name": fn, "width": 100, "height": 80}],
             "categories": [{"id": 1, "name": "sack"}],
             "annotations": [{"image_id": 1, "category_id": 1, "segmentation": [[1, 1, 20, 1, 20, 20]]}]}
        (root / "annotations" / f"{name}.json").write_text(json.dumps(d))
    s = read_source(str(root), "auto", None, "top", ReadStats())
    assert sorted(x.image.name for x in s) == ["a.jpg", "b.jpg"]


def test_test_split_keeps_boxes_as_boxes(tmp_path):
    pool = tmp_path / "pool"
    for g in range(3):
        for i in range(3):
            _img(pool / f"t{g}" / f"{i}.png", seed=g * 10 + i)
            _labelme(pool / f"t{g}" / f"{i}.json", f"{i}.png",
                     [{"label": "sack", "shape_type": "rectangle", "points": [[10, 10], [50, 40]]}])
    gold = tmp_path / "gold"
    _img(gold / "g.png", seed=99)
    _labelme(gold / "g.json", "g.png", [{"label": "sack", "shape_type": "rectangle", "points": [[1, 1], [20, 20]]}])
    out = tmp_path / "ds"
    main(["dataset", "--source", str(pool), "--test-source", str(gold), "--out", str(out), "--val", "0.3"])
    assert len(next((out / "labels" / "test").glob("*.txt")).read_text().split()) == 5
    assert len(next((out / "labels" / "train").glob("*.txt")).read_text().split()) == 9
    info = json.loads((out / "dataset.json").read_text())
    assert info["splits"]["test"]["box_only"] == 1 and info["splits"]["train"]["box_only"] > 0
    assert "val" in yaml.safe_load((out / "data.yaml").read_text())
