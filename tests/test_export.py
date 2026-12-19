"""A silent synthetic clip exercises real decoding, compositing, and encoding."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import numpy as np

from fancam_solo.__main__ import parser, run


class ExportTest(unittest.TestCase):
    def test_dual_output_and_overwrite_protection(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            src = root / "test clip.mp4"
            with av.open(str(src), mode="w") as video:
                stream = video.add_stream("libx264", rate=10)
                stream.codec_context.width = 160
                stream.codec_context.height = 96
                stream.codec_context.pix_fmt = "yuv420p"
                for i in range(10):
                    image = np.full((96, 160, 3), 90 + i * 12, np.uint8)
                    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                    for packet in stream.encode(frame):
                        video.mux(packet)
                for packet in stream.encode():
                    video.mux(packet)
            config = root / "points.json"
            config.write_text(json.dumps({
                "anchors": [{"time": .3, "keep": [[.5, .5]]}],
                "bridges": [[.2, .7]],
            }), encoding="utf-8")
            weights = root / "unused.pt"
            weights.touch()
            out = root / "out.mp4"
            fixed = root / "edit.mp4"
            report = root / "review.json"
            args = parser().parse_args([
                str(src), "-o", str(out), "--points", str(config),
                "--checkpoint", str(weights), "--report", str(report),
                "--repaired", str(fixed), "--background", "black",
            ])
            scores = np.full((10, 128, 128), -10, np.float16)
            scores[:, 10:118, 32:96] = 10
            with patch("fancam_solo.__main__.track", return_value=scores):
                run(args)
                with self.assertRaises(ValueError):
                    run(args)
            for path in (out, fixed):
                with av.open(str(path)) as video:
                    self.assertEqual(len(video.streams.audio), 0)
                    self.assertEqual(video.streams.video[0].average_rate, 10)
                    pictures = [fr.to_ndarray(format="bgr24") for fr in video.decode(video=0)]
                    self.assertEqual(len(pictures), 10)
                    self.assertLess(pictures[0][48, 5].mean(), 10)
                    self.assertGreater(pictures[0][48, 80].mean(), 75)
            edit = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(edit["anchor_frames"], [3])
            self.assertTrue(edit["retimed_seconds"])


if __name__ == "__main__":
    unittest.main()
