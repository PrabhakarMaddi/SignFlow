"""Video decoding, frame preprocessing, and debug artifact utilities for SignFlow."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
from PIL import Image
import torch

from src.dataset.isl_dataset import DEFAULT_MEAN, DEFAULT_STD
from src.dataset.temporal_sampler import TemporalSampler


def read_video_frames(video_path: str | Path) -> Tuple[List[np.ndarray], float]:
    """Open video file and decode all RGB frames using OpenCV."""
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 25.0

    frames: List[np.ndarray] = []
    while True:
        ret, frame_bgr = cap.read()
        if not ret or frame_bgr is None:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)

    cap.release()

    if not frames:
        raise RuntimeError(f"No frames could be decoded from video: {video_path}")

    return frames, float(fps)


def preprocess_video_for_inference(
    video_path: str | Path,
    sampler: Optional[TemporalSampler] = None,
    image_size: int = 112,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> Dict[str, Any]:
    """Decode, temporally sample, resize, and normalize video frames for SignFlow.

    Returns:
        dict containing:
            tensor: (1, 3, T, H, W) float32 PyTorch tensor
            sampled_frames_rgb: List of raw sampled RGB frames (for debug)
            sampled_indices: List[int]
            frames_used: int (T)
            total_frames: int (F)
            fps: float
    """
    raw_frames, fps = read_video_frames(video_path)
    total_frames = len(raw_frames)

    if sampler is None:
        sampler = TemporalSampler(source_fps=fps, target_fps=6.0, min_frames=16, max_frames=48)

    indices = sampler.sample_indices(n_frames=total_frames, target_len=1, is_train=False)
    sampled_rgb = [raw_frames[i] for i in indices]

    mean_arr = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.array(std, dtype=np.float32).reshape(3, 1, 1)

    processed_frames = []
    for f in sampled_rgb:
        # Resize to (image_size, image_size)
        resized = cv2.resize(f, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        # Convert to float [0, 1]
        arr = resized.astype(np.float32) / 255.0
        # (H, W, 3) -> (3, H, W)
        arr = np.transpose(arr, (2, 0, 1))
        # Normalize
        arr = (arr - mean_arr) / std_arr
        processed_frames.append(arr)

    # Stack along axis 1 -> (3, T, H, W)
    clip_np = np.stack(processed_frames, axis=1)
    # Add batch dimension -> (1, 3, T, H, W)
    tensor = torch.from_numpy(clip_np).unsqueeze(0)

    return {
        "tensor": tensor,
        "sampled_frames_rgb": sampled_rgb,
        "sampled_indices": indices,
        "frames_used": len(indices),
        "total_frames": total_frames,
        "fps": fps,
    }


def save_debug_artifacts(
    debug_dir: Path,
    video_stem: str,
    sampled_frames_rgb: List[np.ndarray],
    tensor_shape: Tuple[int, ...],
    logits: np.ndarray,
    decoded_ids: List[int],
    decoded_tokens: List[str],
) -> Path:
    """Save sampled frames, tensor shapes, logits, and token details for inspection."""
    out_dir = debug_dir / video_stem
    frames_dir = out_dir / "sampled_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Save sampled frames as images
    for idx, frame in enumerate(sampled_frames_rgb):
        img_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(frames_dir / f"frame_{idx:03d}.jpg"), img_bgr)

    # Save logits array
    np.save(str(out_dir / "logits.npy"), logits)

    # Prepare summary JSON
    summary = {
        "video": video_stem,
        "tensor_shape": list(tensor_shape),
        "logits_shape": list(logits.shape),
        "logits_min": float(np.min(logits)),
        "logits_max": float(np.max(logits)),
        "logits_mean": float(np.mean(logits)),
        "decoded_token_ids": [int(x) for x in decoded_ids],
        "decoded_token_strings": decoded_tokens,
        "predicted_sequence": " ".join(decoded_tokens),
    }

    with open(out_dir / "debug_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return out_dir
