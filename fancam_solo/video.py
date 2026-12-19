"""Two-pass decoding and H.264 export, with optional source audio."""

from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import subprocess

import av
import cv2 as cv
import imageio_ffmpeg
import numpy as np

from .tracker import frame_path


@dataclass(frozen=True)
class Video:
    count: int
    width: int
    height: int
    fps: Fraction
    audio: str
    audio_offset: float


def prepare(path, folder, size):
    """Keep smaller JPEGs for bidirectional tracking. Render from the original."""
    with av.open(str(path)) as source:
        if not source.streams.video:
            raise ValueError("输入中没有视频轨")
        stream = source.streams.video[0]
        fps = stream.average_rate
        if not fps or fps <= 0:
            raise ValueError("缺少帧率，请先转换为固定帧率 MP4")
        audio = source.streams.audio[0] if source.streams.audio else None
        count = 0
        for j, frame in enumerate(source.decode(video=0)):
            if not j:
                w, h = frame.width, frame.height
                first = frame.time or 0.0
                if w % 2 or h % 2:
                    raise ValueError("H.264 输出要求宽和高均为偶数")
                if getattr(frame, "rotation", 0) % 360:
                    raise ValueError("请先将视频的旋转信息应用到画面，再处理")
                scale = min(1, 1.5 * size / max(w, h))
                dims = (max(2, round(w * scale)), max(2, round(h * scale)))
            if (frame.width, frame.height) != (w, h):
                raise ValueError("不支持中途改变分辨率的视频")
            if frame.time is not None and abs((frame.time - first) * float(fps) - j) > .25:
                raise ValueError("视频时间戳不均匀，请先转换为固定帧率 MP4")
            thumb = cv.resize(frame.to_ndarray(format="bgr24"), dims, interpolation=cv.INTER_AREA)
            ok, data = cv.imencode(".jpg", thumb, [cv.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                raise RuntimeError(f"缓存第 {j} 帧失败")
            data.tofile(frame_path(folder, j))
            count += 1
        if not count:
            raise ValueError("输入中没有可解码的画面")
        offset = 0.0
        if audio and audio.start_time is not None:
            offset = float(audio.start_time * audio.time_base) - first
        return Video(count, w, h, fps, audio.codec_context.name if audio else "", offset)


@contextmanager
def encoder(source, target, meta):
    """FFmpeg receives BGR on stdin. Only audio is mapped from the source."""
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{meta.width}x{meta.height}",
        "-r", str(meta.fps), "-i", "pipe:0",
    ]
    if meta.audio:
        # FFmpeg normalizes the second input by its container start time.
        with av.open(str(source)) as src:
            a = src.streams.audio[0]
            relative = float((a.start_time or 0) * a.time_base) - (src.start_time or 0) / av.time_base
        cmd += ["-itsoffset", str(meta.audio_offset - relative), "-i", str(source),
                "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy" if meta.audio == "aac" else "aac"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-map_metadata", "-1", "-movflags", "+faststart", str(target)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    sent = 0

    def write(frame):
        nonlocal sent
        if frame.shape != (meta.height, meta.width, 3) or frame.dtype != np.uint8:
            raise ValueError("输出帧格式不匹配")
        proc.stdin.write(memoryview(np.ascontiguousarray(frame)))
        sent += 1

    try:
        yield write
    finally:
        try:
            proc.stdin.close()
        finally:
            status = proc.wait()
    if status or sent != meta.count:
        raise RuntimeError(f"编码未完成，FFmpeg 返回 {status}，已写入 {sent}/{meta.count} 帧")
    with av.open(str(target)) as result:
        video = result.streams.video[0]
        if (video.frames != meta.count or video.average_rate != meta.fps
                or bool(result.streams.audio) != bool(meta.audio)):
            raise RuntimeError("导出文件的帧数、帧率或音轨与原片不符")
