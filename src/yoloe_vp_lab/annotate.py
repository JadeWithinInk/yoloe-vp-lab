from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .prompts import PromptSet, Reference

HELP = "drag: box | 0-9: class | u: undo | n/Enter: save & next | q/Esc: quit"
COLORS = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
          (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0)]


def annotate(images: list[Path], classes: list[str], out: Path, max_side: int = 1280) -> PromptSet:
    ps = PromptSet.load(out) if out.exists() else PromptSet(classes, [])
    if ps.classes != classes:
        raise ValueError(f"{out} has classes {ps.classes}, got {classes}")
    done = {r.image.resolve() for r in ps.references}
    win = "yvl-annotate"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    for img_path in images:
        if img_path.resolve() in done:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"skip unreadable {img_path}")
            continue
        scale = min(1.0, max_side / max(img.shape[:2]))
        view = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img.copy()
        boxes: list[list[float]] = []
        state = {"cls": 0, "start": None, "cur": None}

        def on_mouse(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN:
                state["start"], state["cur"] = (x, y), (x, y)
            elif ev == cv2.EVENT_MOUSEMOVE and state["start"]:
                state["cur"] = (x, y)
            elif ev == cv2.EVENT_LBUTTONUP and state["start"]:
                (x0, y0), (x1, y1) = state["start"], (x, y)
                state["start"] = None
                if abs(x1 - x0) > 3 and abs(y1 - y0) > 3:
                    b = np.array([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]) / scale
                    boxes.append([*b.tolist(), state["cls"]])

        cv2.setMouseCallback(win, on_mouse)
        while True:
            canvas = view.copy()
            for b in boxes:
                p = (np.array(b[:4]) * scale).astype(int)
                col = COLORS[int(b[4]) % len(COLORS)]
                cv2.rectangle(canvas, tuple(p[:2]), tuple(p[2:]), col, 2)
                cv2.putText(canvas, classes[int(b[4])], (p[0], max(p[1] - 4, 12)), 0, 0.6, col, 2)
            if state["start"]:
                cv2.rectangle(canvas, state["start"], state["cur"], COLORS[state["cls"] % len(COLORS)], 1)
            cv2.putText(canvas, f"[{state['cls']}] {classes[state['cls']]}  {img_path.name}", (8, 24), 0, 0.7, (0, 255, 0), 2)
            cv2.putText(canvas, HELP, (8, canvas.shape[0] - 10), 0, 0.5, (255, 255, 255), 1)
            cv2.imshow(win, canvas)
            k = cv2.waitKey(20) & 0xFF
            if ord("0") <= k <= ord("9") and k - ord("0") < len(classes):
                state["cls"] = k - ord("0")
            elif k == ord("u") and boxes:
                boxes.pop()
            elif k in (ord("n"), 13):
                if boxes:
                    arr = np.asarray(boxes, np.float32)
                    ps.references.append(Reference(img_path.resolve(), arr[:, :4], arr[:, 4].astype(np.int64)))
                    ps.dump(out)
                break
            elif k in (ord("q"), 27):
                cv2.destroyWindow(win)
                return ps
    cv2.destroyWindow(win)
    return ps
