import unittest

import numpy as np

from fancam_solo.matte import Bridge, composite, refine, review_frames
from fancam_solo.plan import Anchor, bridge_plan, intervals, parse_config, spans


class PlanTests(unittest.TestCase):
    def test_nearest_anchor_visits_every_frame_once(self):
        anchors = [Anchor(j, [[.5, .5]], []) for j in (3, 9, 12)]
        visited = []
        for anchor, before, after in spans(anchors, 18):
            for j in [anchor.frame, *before, *after]:
                expected = min(anchors, key=lambda a: abs(j - a.frame))
                self.assertEqual(expected, anchor)
                visited.append(j)
        self.assertEqual(sorted(visited), list(range(18)))

    def test_config(self):
        cfg = {"anchors": [{"time": 1.3, "keep": [[0, 1]]}], "bridges": [[0, .5]]}
        anchors, gaps = parse_config(cfg, 30, 60)
        self.assertEqual(anchors[0].frame, 39)
        self.assertEqual(gaps, [(0, 15)])
        for bad in ([], [[0, 2]], [[0, .5], [.4, .8]], [[0, .01]], [[1, 0]]):
            invalid = dict(cfg, bridges=bad) if bad else dict(cfg, anchors=[])
            with self.assertRaises(ValueError):
                parse_config(invalid, 30, 60)
        for time, xy in [(0, [-1, .2]), (2, [.5, .5]), (1, [True, 1])]:
            with self.assertRaises(ValueError):
                parse_config({"anchors": [{"time": time, "keep": [xy]}]}, 30, 60)

    def test_stream_matches_plan_even_at_boundaries(self):
        for gaps in ([], [(0, 2)], [(1, 9), (10, 14)], [(0, 19)], [(5, 17)]):
            plan = bridge_plan(gaps, 20, 30)
            stream = Bridge(plan)
            frames = []
            for i in range(20):
                image = np.full((4, 4, 3), i, np.uint8)
                frames.extend(stream.push(i, image))
            self.assertEqual(len(frames), 20)
            self.assertEqual(stream.cache, {})
            for j, image in enumerate(frames):
                a, b, w = plan.get(j, (j, j, 0))
                self.assertAlmostEqual(image.mean(), (1-w) * a + w * b, delta=.501)
                for start, end in gaps:
                    self.assertFalse(start < a < end or start < b < end)

    def test_intervals(self):
        self.assertEqual(intervals([1, 2, 5], 10), [[.1, .3], [.5, .6]])
        self.assertEqual(intervals([], 30), [])


class MatteTests(unittest.TestCase):
    def test_mask_and_background(self):
        scores = np.full((5, 160, 160), -8, np.float16)
        scores[1:4, 20:140, 60:100] = 8
        scores[2, 80, 80] = -1
        scores[2, 4, 4] = 8
        refine(scores)
        self.assertGreater(scores[2, 80, 80], 0)
        self.assertLess(scores[2, 4, 4], 0)
        self.assertEqual(list(review_frames(scores)), [0, 4])
        frame = np.full((320, 180, 3), 200, np.uint8)
        for mode in ("black", "gray", "green", "stage"):
            result = composite(frame, scores[2], mode)
            self.assertEqual(result.shape, frame.shape)
            self.assertEqual(result.dtype, np.uint8)
            self.assertGreater(result[160, 90, 0], 195)
        self.assertEqual(composite(frame, scores[0], "black").max(), 0)


if __name__ == "__main__":
    unittest.main()
