"""Command line entry point for one video."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

import av
import cv2 as cv

from .matte import Bridge, COLORS, composite, refine, review_frames
from .plan import bridge_plan, intervals, parse_config
from .tracker import track
from .video import encoder, prepare


def parser():
    cli = argparse.ArgumentParser(description="保留直拍中的一位主角，替换其余画面")
    cli.add_argument("input", type=Path, help="固定帧率视频")
    cli.add_argument("-o", "--output", type=Path, required=True, help="保留原节拍的 MP4")
    cli.add_argument("--points", type=Path, required=True, help="标注页导出的 JSON")
    cli.add_argument("--checkpoint", type=Path, default=Path("weights/sam2.1_hiera_small.pt"))
    cli.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    cli.add_argument("--size", type=int, choices=[512, 640, 768, 1024], default=640)
    cli.add_argument("--background", choices=[*COLORS, "stage"], default="gray")
    cli.add_argument("--repaired", type=Path, help="另存应用 bridges 的 MP4")
    cli.add_argument("--report", type=Path, help="输出复查时间段 JSON")
    cli.add_argument("--temp-dir", type=Path, help="指定已有的临时文件父目录")
    return cli


def check_paths(args):
    sources = [args.input, args.points, args.checkpoint]
    for path in sources:
        if not path.is_file():
            raise ValueError(f"没有找到文件: {path}")
    outputs = [p for p in (args.output, args.repaired, args.report) if p]
    if len({p.resolve() for p in outputs}) != len(outputs):
        raise ValueError("每个输出文件应使用不同的路径")
    for path in outputs:
        suffix = ".json" if path == args.report else ".mp4"
        if path.suffix.lower() != suffix:
            raise ValueError(f"{path} 需要使用 {suffix} 扩展名")
        if path.exists() or path.is_symlink():
            raise ValueError(f"文件已存在，为避免覆盖请换一个输出名: {path}")
    if args.temp_dir and not args.temp_dir.is_dir():
        raise ValueError("--temp-dir 应指向已有目录")
    return outputs


def run(args):
    outputs = check_paths(args)
    conf = json.loads(args.points.read_text(encoding="utf-8-sig"))
    cv.setNumThreads(2)
    with ExitStack() as stack:
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(
            dir=args.temp_dir, prefix="fancam-")))
        print("准备跟踪帧…", flush=True)
        meta = prepare(args.input, work, args.size)
        fps = float(meta.fps)
        anchors, gaps = parse_config(conf, fps, meta.count)
        if args.repaired and not gaps:
            raise ValueError("--repaired 需要至少一组 bridges 时间点")
        plan = bridge_plan(gaps, meta.count, fps) if args.repaired else {}
        scores = refine(track(work, meta.count, anchors, args.checkpoint, args.size, args.device))
        weak = intervals(review_frames(scores), fps)
        print(f"建议复查 {len(weak)} 段。开始合成…", flush=True)

        # Each staging file lives on its destination volume, even with --temp-dir.
        staged = {}
        for out in outputs:
            out.parent.mkdir(parents=True, exist_ok=True)
            folder = stack.enter_context(tempfile.TemporaryDirectory(dir=out.parent))
            staged[out] = Path(folder) / out.name
        with ExitStack() as streams:
            original = streams.enter_context(av.open(str(args.input)))
            write = streams.enter_context(encoder(args.input, staged[args.output], meta))
            if args.repaired:
                edit = Bridge(plan)
                write_edit = streams.enter_context(encoder(args.input, staged[args.repaired], meta))
            for j, frame in enumerate(original.decode(video=0)):
                result = composite(frame.to_ndarray(format="bgr24"), scores[j], args.background)
                write(result)
                if args.repaired:
                    for item in edit.push(j, result):
                        write_edit(item)
        if args.report:
            report = {
                "frames": meta.count, "fps": str(meta.fps),
                "width": meta.width, "height": meta.height,
                "anchor_frames": [a.frame for a in anchors],
                "small_mask_seconds": weak, "retimed_seconds": intervals(plan, fps),
            }
            staged[args.report].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for path, temp in staged.items():
            # Opening with exclusive creation prevents replacing pre-existing files.
            with path.open("xb"):
                pass
            temp.replace(path)
            print(f"Saved {path}")


def main():
    cli = parser()
    try:
        run(cli.parse_args())
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        cli.exit(1, f"处理失败: {exc}\n")


if __name__ == "__main__":
    main()
