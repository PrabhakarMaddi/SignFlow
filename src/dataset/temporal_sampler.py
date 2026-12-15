"""Temporal sampling and variable-length batch collation for SignFlow."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
import torch


class TemporalSampler:
    """Temporal sampling strategy for SignFlow continuous sign recognition.

    Paper & Architecture Strategy:
    - Continuous video is originally recorded at ~25 FPS.
    - We sample at approximately 6 FPS (stride k = round(source_fps / target_fps) = 4).
    - To satisfy CTC constraints:
        Output temporal length T must be >= target sequence length L (T >= L).
    - If the sequence after 6 FPS downsampling has fewer than min_frames (e.g., 16),
      we interpolate frames across the duration to guarantee sufficient temporal resolution
      for CTC alignment and 3D spatio-temporal convolutions.
    - If a sequence exceeds max_frames (e.g., 48), it is uniformly subsampled to max_frames
      to prevent VRAM spikes on RTX 2050 (4 GB).
    """

    def __init__(
        self,
        source_fps: float = 25.0,
        target_fps: float = 6.0,
        min_frames: int = 16,
        max_frames: int = 48,
        mode: str = "dynamic_fps",
    ) -> None:
        self.source_fps = float(source_fps)
        self.target_fps = float(target_fps)
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)
        self.mode = mode
        self.stride = max(1, int(round(self.source_fps / self.target_fps)))

    def sample_indices(
        self,
        n_frames: int,
        target_len: int = 1,
        is_train: bool = False,
    ) -> List[int]:
        if n_frames <= 0:
            return [0] * self.min_frames

        # Required minimum length to avoid CTC zero-gradient condition
        required_min = max(self.min_frames, target_len + 2)

        if self.mode == "fps":
            indices = list(range(0, n_frames, self.stride))
            if len(indices) < required_min:
                # Interpolate if fewer than required
                indices = np.linspace(0, n_frames - 1, num=required_min)
                indices = np.clip(np.round(indices).astype(int), 0, n_frames - 1).tolist()
            elif len(indices) > self.max_frames:
                indices = np.linspace(0, n_frames - 1, num=self.max_frames)
                indices = np.clip(np.round(indices).astype(int), 0, n_frames - 1).tolist()
            return indices

        elif self.mode == "uniform":
            # Sample exactly min_frames uniformly
            num = self.min_frames
            indices = np.linspace(0, n_frames - 1, num=num)
            return np.clip(np.round(indices).astype(int), 0, n_frames - 1).tolist()

        # Default: "dynamic_fps"
        # Stride at ~6 FPS:
        if is_train and n_frames > self.stride * required_min:
            # Training jitter: random start offset in [0, stride - 1]
            offset = np.random.randint(0, self.stride)
            indices = list(range(offset, n_frames, self.stride))
        else:
            indices = list(range(0, n_frames, self.stride))

        if len(indices) < required_min:
            # Dense linear interpolation across sequence
            idx_arr = np.linspace(0, n_frames - 1, num=required_min)
            indices = np.clip(np.round(idx_arr).astype(int), 0, n_frames - 1).tolist()
        elif len(indices) > self.max_frames:
            idx_arr = np.linspace(0, n_frames - 1, num=self.max_frames)
            indices = np.clip(np.round(idx_arr).astype(int), 0, n_frames - 1).tolist()

        return indices


def pad_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length video clips and gloss targets into padded tensors.

    Returns:
        clips: (B, C, max_T, H, W) float32 tensor
        padding_mask: (B, max_T) boolean tensor (True where padded)
        input_lens: (B,) int64 tensor containing valid T for each sequence
        targets: (N_total_targets,) int64 concatenated 1D tensor for CTCLoss
        target_lens: (B,) int64 tensor containing target lengths
        metadata: list of sample metadata dicts
    """
    b = len(batch)
    # clip shape is (C, T, H, W)
    input_lens_list = [item["clip"].shape[1] for item in batch]
    max_t = max(input_lens_list)
    c, _, h, w = batch[0]["clip"].shape

    padded_clips = torch.zeros((b, c, max_t, h, w), dtype=torch.float32)
    padding_mask = torch.ones((b, max_t), dtype=torch.bool)
    input_lens = torch.tensor(input_lens_list, dtype=torch.long)

    target_list: List[torch.Tensor] = []
    target_lens_list: List[int] = []
    metadata = []

    for i, item in enumerate(batch):
        t_len = item["clip"].shape[1]
        padded_clips[i, :, :t_len, :, :] = item["clip"]
        padding_mask[i, :t_len] = False  # False means valid frame, True means padding

        target = item["target"]
        target_list.append(target)
        target_lens_list.append(len(target))

        metadata.append({
            "sentence": item.get("sentence", ""),
            "signer_id": item.get("signer_id", ""),
            "gloss_tokens": item.get("gloss_tokens", []),
        })

    targets = torch.cat(target_list, dim=0) if target_list else torch.empty((0,), dtype=torch.long)
    target_lens = torch.tensor(target_lens_list, dtype=torch.long)

    return {
        "clips": padded_clips,
        "padding_mask": padding_mask,
        "input_lens": input_lens,
        "targets": targets,
        "target_lens": target_lens,
        "metadata": metadata,
    }
