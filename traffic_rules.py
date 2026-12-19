"""02 静态图组：人车分计、相邻帧关联和穿行证据。无跨批次标识。

调用方完成模型分数过滤；输入为 (YOLOX 类别, [x1,y1,x2,y2,score])，
坐标归一化。-1 是交通专用模型单独输出的骑行者类别。
"""
import math

import cv2
import numpy as np


def _foot(box):
    return ((box[0] + box[2]) * .5, box[3])


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def _iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1e-10, _area(a) + _area(b) - w * h)


def _mark(box, category, label, hot=False):
    return dict(box=box[:4], score=round(box[4], 3), category=category, label=label, hot=hot)


def _riders(people, vehicles):
    """优先使用模型明示的骑手；几何关系只标为疑似，不能凭相交认定骑行。"""
    riders = {i for i, (k, _) in enumerate(people) if k == -1}
    pairs = []
    for j, v in enumerate(vehicles):
        if v['cls'] not in (1, 3):
            continue
        left, top, right, bottom = v['box'][:4]
        w, h = right - left, bottom - top
        for i, (k, b) in enumerate(people):
            x, y = _foot(b)
            # 上身位于车框上方、脚部落在车框中段；并行推车者通常脚已落地。
            offset = abs(x - v['pt'][0]) / w
            if (offset <= .4 and top + .12*h < y < bottom - .1*h
                    and b[1] < top - .12*h and b[3] - b[1] > .55*h):
                pairs.append((k != -1, offset, i, j))
    used, used_bikes = set(), set()
    for _, _, i, j in sorted(pairs):
        if i not in used and j not in used_bikes:
            riders.add(i)
            used.add(i)
            used_bikes.add(j)
    return riders


def _associate(current, previous, dt):
    """自实现的高低分两阶段贪心关联；底点运动预测辅以形状和重叠程度。"""
    if dt <= 0:
        return {}
    pairs = []
    # 拉长采样间隔时允许更大的位移；不要用固定 0.36 阻断 3 秒及以上的快速穿行。
    gate = min(.68, .26 + .12 * dt)
    for i, v in enumerate(current):
        for j, u in enumerate(previous):
            if v['kind'] != u['kind'] or (v['cls'] == 3) != (u['cls'] == 3):
                continue
            dist = math.dist(u['pt'], v['pt'])
            if dist > gate:
                continue
            shape = abs(math.log(_area(v['box']) / _area(u['box'])))
            if shape > math.log(3.5):
                continue
            predicted = tuple(x + dv * dt for x, dv in zip(u['pt'], u['velocity']))
            error = math.dist(predicted, v['pt'])
            cost = .65 * error + .35 * dist + .08 * shape - .04 * _iou(u['box'], v['box'])
            pairs.append((v['box'][4] < .55, cost, i, j, dist))
    matches, used = {}, set()
    for _, _, i, j, dist in sorted(pairs):
        if i not in matches and j not in used:
            matches[i] = (previous[j], dist)
            used.add(j)
    return matches


def traffic(objs, state, t, c):
    """一张图仅描述占用；只有同组相邻两张可匹配的图才会触发事件。"""
    if c.get('independent'):
        state = {}
    poly = np.asarray(c['roi'], dtype=np.float32)
    persons, vehicles = [], []
    for k, raw in sorted(objs, key=lambda x: -x[1][4]):
        b = [float(x) for x in raw[:5]]
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        if k in (0, -1):
            persons.append((k, b))
        elif k in (1, 2, 3, 5, 7):
            if any(_iou(b, v['box']) > .53 for v in vehicles):
                continue
            bike = k == 1 or (k == 3 and c.get('motoBike', False))
            p = _foot(b)
            margin = cv2.pointPolygonTest(poly, p, True)
            vehicles.append(dict(cls=k, kind=1 if bike else 2, box=b, pt=p, margin=margin,
                                 velocity=(0., 0.), quick=False))

    riders = _riders(persons, vehicles)
    walkers, boxes = [], []
    for i, (k, b) in enumerate(persons):
        if i not in riders:
            walkers.append(_foot(b))
            label = '行人'
        else:
            label = '骑行者' if k == -1 else '疑似骑行者'
        # COCO person 标注包含骑手；人框评测与行人业务计数分开。
        boxes.append(_mark(b, '行人', label))

    dt = t - state.get('time', t)
    matches = _associate(vehicles, state.get('last', []), dt)
    entered = fast = occupied = 0
    for i, v in enumerate(vehicles):
        prev, dist = matches.get(i, (None, 0))
        zone = v['margin'] >= 0
        occupied += int(zone)
        # 越过边线后需明确退出才可再次驶入，避免框边缘抖动重复计数。
        entered_now = bool(prev and prev['outside'] and zone)
        v['outside'] = v['margin'] < -.005 or (not zone and bool(prev and prev['outside']))
        if prev:
            v['velocity'] = tuple((x - y) / dt for x, y in zip(v['pt'], prev['pt']))
            v['quick'] = (v['kind'] == 1 and dist / dt > c['speed'] / 100 + 1e-8
                          and sum(math.dist(w, v['pt']) < .32 for w in walkers) >= 2)
        quick_now = v['quick'] and not prev['quick']
        entered += int(entered_now)
        fast += int(quick_now)
        name = '非机动车' if v['kind'] == 1 else '机动车'
        label = name + (' · 驶入' if entered_now else ' · 区内' if zone else '')
        if v['quick']:
            label += ' · 快速' if quick_now else ' · 快速持续'
        boxes.append(_mark(v['box'], name, label, entered_now or quick_now))

    flow = state.get('flow', 0) + len(vehicles) - len(matches)
    entries = state.get('entries', 0) + entered
    state.update(last=vehicles, time=t, flow=flow, entries=entries)
    bikes = sum(v['kind'] == 1 for v in vehicles)
    metrics = {'行人': len(walkers), '骑行者': len(riders), '非机动车': bikes,
               '机动车': len(vehicles) - bikes, '估算车流': flow, '累计驶入': entries}
    detail = f'禁行区内 {occupied} 辆 · 新驶入 {entered} · 快速穿行 {fast} 次（新增）。'
    if not matches:
        detail += '无连续匹配，不能判断驶入或速度。'
    elif dt > 5:
        detail += '采样间隔偏长，跨图匹配与判速需复核。'
    else:
        detail += '速度为相对画幅位移，非实际车速。'
    if any(persons[i][0] == 0 for i in riders):
        detail += '疑似骑行者按人车位置估计，已从行人中分列。'
    return dict(boxes=boxes, alarm=bool(entered or fast), detail=detail, metrics=metrics,
                value=len(vehicles), entered=entered, fast=fast, occupied=occupied)
