"""Rolling SAM 2 memory. See requirements.txt for the matching upstream revision."""

from contextlib import nullcontext
from pathlib import Path

import cv2 as cv
import numpy as np

from .plan import spans


def frame_path(folder, j):
    return folder / f"{j:08d}.jpg"


def track(folder: Path, count, anchors, checkpoint, size, device):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("未找到 CUDA 设备，请检查 PyTorch 或改用 --device cpu")
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    print(f"SAM 2.1 Small | {device} | {size}px | {count} frames", flush=True)
    model = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_s.yaml", str(checkpoint), device=device,
        hydra_overrides_extra=[f"++model.image_size={size}"],
        apply_postprocessing=False,
    )
    mean = torch.tensor([.485, .456, .406], device=device)[:, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[:, None, None]
    scores = np.empty((count, size // 4, size // 4), dtype=np.float16)
    done = 0

    def step(j, bank=None, anchor=None, reverse=False):
        nonlocal done
        bgr = cv.imdecode(np.fromfile(frame_path(folder, j), np.uint8), cv.IMREAD_COLOR)
        rgb = cv.cvtColor(cv.resize(bgr, (size, size)), cv.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).to(device).permute(2, 0, 1) / 255.0
        features = model.forward_image(((x - mean) / std).unsqueeze(0))
        _, vision, pos, shapes = model._prepare_backbone_features(features)
        clicks = None
        if anchor is not None:
            coords = np.asarray(anchor.keep + anchor.drop, dtype=np.float32)
            labels = [1] * len(anchor.keep) + [0] * len(anchor.drop)
            clicks = {
                "point_coords": torch.tensor(coords * size, device=device)[None],
                "point_labels": torch.tensor([labels], dtype=torch.int32, device=device),
            }
        result = model.track_step(
            frame_idx=j, is_init_cond_frame=anchor is not None,
            current_vision_feats=vision, current_vision_pos_embeds=pos, feat_sizes=shapes,
            point_inputs=clicks, mask_inputs=None, output_dict=bank, num_frames=count,
            track_in_reverse=reverse,
        )
        scores[j] = result["pred_masks"][0, 0].half().cpu().numpy()
        done += 1
        if done % 100 == 0 or done == count:
            print(f"Tracking {done}/{count}", flush=True)
        return {k: result[k] for k in ("maskmem_features", "maskmem_pos_enc", "obj_ptr")}

    with torch.inference_mode(), precision:
        keys = {a.frame: step(a.frame, anchor=a) for a in anchors}
        history_size = max(model.num_maskmem, model.max_obj_ptrs_in_encoder)
        for anchor, before, after in spans(anchors, count):
            nearest = sorted(keys, key=lambda t: abs(t - anchor.frame))[:3]
            for sequence in (before, after):
                history = {}
                bank = {
                    "cond_frame_outputs": {t: keys[t] for t in nearest},
                    "non_cond_frame_outputs": history,
                }
                for j in sequence:
                    history[j] = step(j, bank=bank, reverse=sequence.step < 0)
                    if len(history) > history_size:
                        del history[next(iter(history))]
    if done != count:
        raise RuntimeError("跟踪帧数与输入不符")
    return scores
