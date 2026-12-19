# -*- coding: utf-8 -*-
"""多模型候选融合引擎（仅随包 Apache-2.0 官方 YOLOX ONNX，本机 CPU）。

默认 mwst = YOLOX-M 整图 + YOLOX-S 2×2 重叠切片（本机单图 ≤1 秒）；
可选 lmst = YOLOX-L 整图 + M 整图 + S 切片（精度更高、本机 >1 秒）。经 fusion 融合，
在不引入 torch / AGPL 权重 / 跨题目录依赖的前提下提升小目标与重叠目标召回。
输出与 analysis.candidates 约定一致：[(coco_id, [x1,y1,x2,y2,score] 归一化)]。
"""
import os
import threading

import cv2
import numpy as np
import onnxruntime as ort

import detector
import fusion

ROOT = os.path.dirname(os.path.abspath(__file__))
PATHS = {k: os.path.join(ROOT, "models", f"yolox_{k}.onnx") for k in ("s", "m", "l")}
CLS = (0, 1, 2, 3, 5, 7)
RAW = 0.04

ENGINE_STREAMS = {
    "s": ("sw",), "m": ("mw",), "l": ("lw",),
    "sm": ("sw", "mw"), "lm": ("lw", "mw"),
    "st": ("sw", "st"), "mt": ("mw", "mt"), "lt": ("lw", "lt"),
    "lmst": ("lw", "mw", "st"), "lmt": ("lw", "mw", "mt"),
    "lwlt": ("lw", "lt"), "smst": ("sw", "mw", "st"),
    "mwst": ("mw", "st"),
}
# 默认 mwst（M 整图 + S 切片）：本机实测单图 ≤1 秒；lmst 精度更高但本机 >1 秒，仅作可选档。
DEFAULT = "mwst"
PEAK = 0.5
THREADS = min(8, os.cpu_count() or 4)

_sessions = {}
_lock = threading.Lock()


def _sess(key):
    with _lock:
        if key not in _sessions:
            ort.disable_telemetry_events()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = THREADS
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            _sessions[key] = ort.InferenceSession(
                PATHS[key], sess_options=opts, providers=["CPUExecutionProvider"])
        return _sessions[key]


def _props(key, img, left, top, right, bottom):
    """一次前向，返回原图像素坐标 [x1,y1,x2,y2,score,coco]。"""
    sess = _sess(key)
    size = 640
    W, H = right - left, bottom - top
    s = size / max(W, H)
    rw, rh = max(1, int(W * s)), max(1, int(H * s))
    buf = np.full((size, size, 3), 114, np.uint8)
    cv2.resize(img[top:bottom, left:right], (rw, rh), dst=buf[:rh, :rw])
    pred = sess.run(None, {"images": np.ascontiguousarray(buf.transpose(2, 0, 1)[None], np.float32)})[0][0]
    obj = pred[:, 4]
    out = []
    for c in CLS:
        sc = obj * pred[:, 5 + c]
        keep = sc >= RAW
        if not keep.any():
            continue
        grid = detector._GRID[keep]
        scale = grid[:, 2:3] * np.array([W / rw, H / rh], np.float32)
        center = (pred[keep, :2] + grid[:, :2]) * scale + [left, top]
        rad = np.exp(pred[keep, 2:4]) * scale * .5
        boxes = np.column_stack((center - rad, center + rad, sc[keep]))
        margin = 4 / s
        x1, y1, x2, y2 = boxes[:, :4].T
        valid = ((left == 0) | (x1 > margin)) & ((top == 0) | (y1 > margin))
        valid &= (right == img.shape[1]) | (x2 < W - margin)
        valid &= (bottom == img.shape[0]) | (y2 < H - margin)
        boxes = boxes[valid]
        if len(boxes):
            boxes[:, :4] += (left, top, left, top)
            out.append(np.column_stack((boxes, np.full(len(boxes), c, np.float32))))
    return np.vstack(out) if out else np.zeros((0, 6), np.float32)


def _stream(key, img, mode):
    h, w = img.shape[:2]
    if mode == "w":
        raw = _props(key, img, 0, 0, w, h)
    else:
        parts = []
        oy, ox = int(h * .1), int(w * .1)
        for iy in range(2):
            for ix in range(2):
                y0, x0 = iy * h // 2, ix * w // 2
                y1 = min(h, y0 + h // 2 + oy) if iy == 0 else h
                x1 = min(w, x0 + w // 2 + ox) if ix == 0 else w
                parts.append(_props(key, img, x0, y0, x1, y1))
        raw = np.vstack(parts)
    rows = []
    for c in CLS:
        sub = raw[raw[:, 5] == c][:, :5]
        if not len(sub):
            continue
        for r in detector._merge(sub.copy(), w, h):
            rows.append(list(r) + [c])
    return np.array(rows, np.float32).reshape(-1, 6)


def candidates(im, ids, confidence, precise=False, engine=None, peak=PEAK):
    keys = ENGINE_STREAMS.get(engine or DEFAULT, ENGINE_STREAMS[DEFAULT])
    # 权重缺失时自动降级：只用磁盘上已有的模型流（例如仅下载到 yolox_s/m 时跳过 lw）。
    keys = [k for k in keys if os.path.isfile(PATHS[k[0]])] or ENGINE_STREAMS["s"]
    streams = []
    for k in keys:
        arr = _stream(k[0], im, k[1])
        streams.append([(int(r[5]), [float(v) for v in r[:5]]) for r in arr])
    fused = fusion.fuse(streams, confidence, 0.5, peak)
    return [(k, b) for k, b in fused if k in ids]


def warmup():
    dummy = np.full((640, 640, 3), 114, np.uint8)
    for k in ("s", "m", "l"):
        if os.path.isfile(PATHS[k]):
            _props(k, dummy, 0, 0, 640, 640)