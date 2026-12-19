"""Refine a single dancer's mask, then composite without exposing the crowd."""

import cv2 as cv
import numpy as np


COLORS = {"gray": (119, 119, 119), "green": (0, 255, 0), "black": (0, 0, 0)}


def refine(scores):
    """Correct isolated sign flips and remove speckles. Keep detached hands."""
    for j, raw in enumerate(scores):
        a = np.nan_to_num(raw.astype(np.float32), nan=-10.0)
        if 0 < j < len(scores) - 1:
            b, c = (scores[k].astype(np.float32) for k in (j-1, j+1))
            flip = (np.sign(b) == np.sign(c)) & (np.sign(a) != np.sign(b))
            weak = np.where(np.abs(b) < np.abs(c), b, c)
            a[flip] = .41 * a[flip].clip(-5, 5) + .59 * weak[flip].clip(-9, 9)
        n, labels, stats, centers = cv.connectedComponentsWithStats((a > -.3).astype("uint8"))
        if n > 2:
            main = 1 + np.argmax(stats[1:, -1])
            scale = a.size / (160 * 160)
            for k in range(1, n):
                if k == main:
                    continue
                area = stats[k, -1] / scale
                distance = abs(centers[k, 0] - centers[main, 0]) / a.shape[1]
                if area < 10 or (area < 80 and distance > .43):
                    a[labels == k] = -8
        scores[j] = a
    return scores


def guide(frame, score):
    """Use local luminance to align the soft matte with visible edges."""
    h, w = frame.shape[:2]
    dims = (max(1, w // 2), max(1, h // 2))
    y = cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), dims).astype("float32")
    rough = cv.resize(score.astype("float32"), dims)
    a = np.clip((rough + 2.4) * .42, 0, 1)
    kernel = max(3, round(min(dims) / 44) | 1)

    def avg(x):
        return cv.blur(x, (kernel, kernel))

    y0, a0 = avg(y), avg(a)
    slope = (avg(y * a) - y0 * a0) / (avg(y * y) - y0 * y0 + 55)
    fine = avg(slope) * y + avg(a0 - slope * y0)
    return cv.resize(np.clip((fine - .11) * 1.42, 0, 1), (w, h))


def composite(frame, score, background):
    h, w = frame.shape[:2]
    alpha = guide(frame, score)[:, :, None]
    if background == "stage":
        # Derive only a color profile. Never copy a whole background region.
        small = cv.resize(frame, (80, 64), interpolation=cv.INTER_AREA)
        border = np.concatenate((small[:, :14], small[:, -14:]), axis=1)
        color = np.median(border, axis=1).astype("float32")[:, None]
        color = cv.GaussianBlur(color, (1, 31), 5)
        bg = cv.resize(color, (1, h))
    else:
        bg = np.asarray(COLORS[background], dtype="float32")
    return (frame * alpha + bg * (1 - alpha)).clip(0, 255).astype("uint8")


def review_frames(scores):
    area = np.array([(a > 0).mean() for a in scores])
    return np.flatnonzero(area < max(.01, .4 * np.median(area)))


class Bridge:
    """Read a forward-only stream once. Retain only frames used by a later edit."""

    def __init__(self, plan):
        self.plan = plan
        self.last_use = {}
        for j, (a, b, _) in plan.items():
            for k in (a, b):
                self.last_use[k] = j
        self.cache = {}
        self.next_output = 0

    def push(self, index, image):
        if index not in self.plan or index in self.last_use:
            self.cache[index] = image
        while self.next_output <= index:
            j = self.next_output
            a, b, w = self.plan.get(j, (j, j, 0.0))
            if max(a, b) > index:
                break
            if a == b:
                yield self.cache[a]
            else:
                yield cv.addWeighted(self.cache[a], 1 - w, self.cache[b], w, 0)
            for k in {a, b}:
                if self.last_use.get(k, k) == j:
                    del self.cache[k]
            self.next_output += 1
