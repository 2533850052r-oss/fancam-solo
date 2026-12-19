"""Prompt validation and a frame-accurate, optional occlusion edit list."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Anchor:
    frame: int
    keep: list
    drop: list


def parse_config(data, fps, count):
    """Convert normalized click positions and seconds to a checked edit plan."""
    def frame(seconds):
        if (type(seconds) not in (int, float) or not math.isfinite(seconds)
                or not 0 <= seconds < count / fps):
            raise ValueError(f"时间超出视频范围或无效: {seconds!r}")
        return min(count - 1, int(seconds * fps + 1e-6))

    def points(items):
        if not isinstance(items, list):
            raise ValueError("坐标应为二维数组")
        for xy in items:
            if (not isinstance(xy, list) or len(xy) != 2 or
                    not all(type(n) in (int, float) and 0 <= n <= 1 for n in xy)):
                raise ValueError(f"坐标应为 [0,1] 范围内的 [x,y]: {xy!r}")
        return items

    if not isinstance(data, dict) or not isinstance(data.get("anchors"), list):
        raise ValueError("配置缺少 anchors 数组")
    anchors = []
    for item in data["anchors"]:
        if not isinstance(item, dict) or "time" not in item or not item.get("keep"):
            raise ValueError("每个标记帧都需要 time 和至少一个 keep 点")
        anchors.append(Anchor(frame(item["time"]), points(item["keep"]),
                              points(item.get("drop", []))))
    anchors.sort(key=lambda a: a.frame)
    if not anchors or len({a.frame for a in anchors}) != len(anchors):
        raise ValueError("至少需要一个标记帧，同帧的点请合并在一起")
    gaps = []
    if not isinstance(data.get("bridges", []), list):
        raise ValueError("bridges 应为数组")
    for pair in data.get("bridges", []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("每个修补区间需提供起止时间")
        a, b = map(frame, pair)
        if b - a < 2 or (gaps and a <= gaps[-1][1]):
            raise ValueError("修补区间需按时间排列、互不重叠，端点间至少有一帧")
        gaps.append((a, b))
    return anchors, gaps


def spans(anchors, count):
    """Assign every frame to its nearest anchor. Ties go to the earlier one."""
    for k, anchor in enumerate(anchors):
        j = anchor.frame
        left = (anchors[k-1].frame + j) // 2 + 1 if k else 0
        right = (anchors[k+1].frame + j) // 2 + 1 if k + 1 < len(anchors) else count
        yield anchor, range(j - 1, left - 1, -1), range(j + 1, right)


def bridge_plan(gaps, count, fps):
    """Map output indices to two visible source indices and a blend weight."""
    plan = {}
    for i, (a, b) in enumerate(gaps):
        extra = min(round(0.7 * fps), (b - a) // 2)
        first = max(0, a - extra)
        last = min(count - 1, b + extra)
        if i:
            first = max(first, (a + gaps[i-1][1]) // 2 + 1)
        if i + 1 < len(gaps):
            last = min(last, (b + gaps[i+1][0]) // 2)
        mid = (a + b) / 2
        radius = min(2, (b - a) / 2)
        for j in range(first, last + 1):
            if j < mid - radius:
                k = round(first + (a - first) * (j - first) / (mid - radius - first))
                plan[j] = (k, k, 0.0)
            elif j > mid + radius:
                k = round(last - (last - b) * (last - j) / (last - mid - radius))
                plan[j] = (k, k, 0.0)
            else:
                t = (j - mid + radius) / (2 * radius)
                plan[j] = (a, b, t * t * (3 - 2 * t))
    return plan


def intervals(indices, fps):
    """Return half-open intervals in seconds."""
    result = []
    for j in sorted(indices):
        if not result or j != result[-1][1]:
            result.append([int(j), int(j) + 1])
        else:
            result[-1][1] += 1
    return [[round(a / fps, 5), round(b / fps, 5)] for a, b in result]
