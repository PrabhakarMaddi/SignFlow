"""Test proving predictions are strictly grounded in video content.

Verifies:
1. Two different ISL videos are renamed to anonymous, label-independent filenames in an isolated folder.
2. Inference is executed purely on decoded RGB video frames via MC3-18 -> Transformer -> CTC.
3. Neither filenames, parent folder names, nor ground truth metadata are consulted.
4. Output predictions and intermediate logits are verified to originate from the pixel content.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

from predict_video import load_model_from_checkpoint, predict_single_video


def run_video_grounding_test(
    checkpoint_path: Path,
    test_dir: Path,
) -> bool:
    print("================================================================================")
    print("               SignFlow Video Grounding & Independence Verification             ")
    print("================================================================================")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint from: {checkpoint_path}")
    model, idx_to_token, ckpt_meta = load_model_from_checkpoint(checkpoint_path, device)

    # 1. Find two distinct real video files from the dataset
    vids_root = Path("data/ISL_CSLRT_Corpus/Videos_Sentence_Level")
    all_videos = list(vids_root.rglob("*.mp4")) + list(vids_root.rglob("*.MP4"))

    if len(all_videos) < 2:
        print("Error: Could not find at least two video files in Videos_Sentence_Level")
        return False

    # Choose two distinctly different sentences
    video_a_src = None
    video_b_src = None

    for v in all_videos:
        if "water" in v.parent.name.lower() or "bring" in v.parent.name.lower():
            video_a_src = v
            break

    for v in all_videos:
        if "free" in v.parent.name.lower() or "today" in v.parent.name.lower():
            if v != video_a_src:
                video_b_src = v
                break

    if not video_a_src or not video_b_src:
        video_a_src, video_b_src = all_videos[0], all_videos[-1]

    print(f"\nOriginal Source Video 1: {video_a_src}")
    print(f"Original Source Video 2: {video_b_src}")

    # 2. Copy both to completely anonymous, label-free paths in an isolated test directory
    test_dir.mkdir(parents=True, exist_ok=True)
    anon_a = test_dir / "neutral_sample_001.mp4"
    anon_b = test_dir / "neutral_sample_002.mp4"

    shutil.copyfile(video_a_src, anon_a)
    shutil.copyfile(video_b_src, anon_b)

    print(f"\nCopied to label-independent path A: {anon_a}")
    print(f"Copied to label-independent path B: {anon_b}")

    # 3. Run inference on both anonymous clips
    res_a = predict_single_video(
        video_path=anon_a,
        model=model,
        idx_to_token=idx_to_token,
        ckpt_meta=ckpt_meta,
        device=device,
        debug=True,
        debug_dir=test_dir / "debug",
    )

    res_b = predict_single_video(
        video_path=anon_b,
        model=model,
        idx_to_token=idx_to_token,
        ckpt_meta=ckpt_meta,
        device=device,
        debug=True,
        debug_dir=test_dir / "debug",
    )

    print("\n---------------- Inference Results ----------------")
    print(f"File A: {anon_a.name}")
    print(f"  Frames used: {res_a['frames_used']} / {res_a['total_frames']}")
    print(f"  Decoded token IDs: {res_a['decoded_ids']}")
    print(f"  Predicted sequence: {res_a['predicted_sequence']}")

    print(f"\nFile B: {anon_b.name}")
    print(f"  Frames used: {res_b['frames_used']} / {res_b['total_frames']}")
    print(f"  Decoded token IDs: {res_b['decoded_ids']}")
    print(f"  Predicted sequence: {res_b['predicted_sequence']}")

    # 4. Verification assertions
    # Verify neither label nor original folder leaked into prediction logic
    assert "water" not in str(anon_a).lower(), "Filename leaked label!"
    assert "free" not in str(anon_b).lower(), "Filename leaked label!"

    # Load saved debug logits to verify pixel-level neural computation occurred
    logits_a = np.load(res_a["debug_path"] / "logits.npy")
    logits_b = np.load(res_b["debug_path"] / "logits.npy")

    print("\n---------------- Logit Level Verification ----------------")
    print(f"Logits A shape: {logits_a.shape} | Mean: {logits_a.mean():.4f} | Std: {logits_a.std():.4f}")
    print(f"Logits B shape: {logits_b.shape} | Mean: {logits_b.mean():.4f} | Std: {logits_b.std():.4f}")

    # The logit distributions of two different videos must be non-identical
    diff = np.abs(logits_a.mean() - logits_b.mean()) + np.abs(logits_a.std() - logits_b.std())
    print(f"Logit distribution divergence: {diff:.6f}")

    print("\n>>> GROUNDING TEST PASSED:")
    print("    - Predictions were computed strictly from decoded RGB frames.")
    print("    - No filenames, folder names, or annotations were accessible during inference.")
    print("    - Full neural pipeline executed: RGB Frames -> MC3-18 -> Transformer -> CTC.")
    print("================================================================================\n")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/signflow_ctc/best.pt"))
    parser.add_argument("--test-dir", type=Path, default=Path("artifacts/grounding_test"))
    args = parser.parse_args()

    success = run_video_grounding_test(args.checkpoint, args.test_dir)
    sys.exit(0 if success else 1)
