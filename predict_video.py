"""SignFlow Video Inference CLI.

Generates continuous Indian Sign Language gloss predictions from raw video frames.
Does NOT read or copy the video filename, parent folder name, or any ground truth metadata.
Strictly processes decoded RGB frames through MC3-18 -> Transformer -> Greedy CTC decoding.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional
import torch

from src.dataset.temporal_sampler import TemporalSampler
from src.models.signflow_model import SignFlowModel
from src.utils.ctc_utils import ctc_greedy_decode, tokens_to_gloss_string
from src.utils.video_utils import preprocess_video_for_inference, save_debug_artifacts


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SignFlowModel, Dict[int, str], Dict[str, any]]:
    """Load SignFlow model and vocabulary from saved checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("model_config", {})
    vocab = ckpt.get("vocabulary", {})
    token_to_idx = vocab.get("token_to_idx", {})
    idx_to_token = vocab.get("idx_to_token", {})

    # Ensure integer keys in idx_to_token
    idx_to_token = {int(k): v for k, v in idx_to_token.items()}

    vocab_size = cfg.get("vocab_size", len(token_to_idx))
    hidden_dim = cfg.get("hidden_dim", 256)
    num_layers = cfg.get("num_layers", 2)
    num_heads = cfg.get("num_heads", 4)
    dim_feedforward = cfg.get("dim_feedforward", 512)
    dropout = cfg.get("dropout", 0.1)

    model = SignFlowModel(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        pretrained_backbone=False,  # Weights are restored directly from checkpoint
    )

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    return model, idx_to_token, ckpt


def predict_single_video(
    video_path: Path,
    model: SignFlowModel,
    idx_to_token: Dict[int, str],
    ckpt_meta: Dict[str, any],
    device: torch.device,
    debug: bool = False,
    debug_dir: Optional[Path] = None,
) -> Dict[str, any]:
    """Run genuine end-to-end inference on a single video file."""
    frame_size = ckpt_meta.get("frame_size", 112)
    norm = ckpt_meta.get("normalization_values", {})
    mean = norm.get("mean", (0.485, 0.456, 0.406))
    std = norm.get("std", (0.229, 0.224, 0.225))

    sampling_cfg = ckpt_meta.get("sampling_config", {})
    target_fps = sampling_cfg.get("target_fps", 6.0)
    min_frames = sampling_cfg.get("min_frames", 16)
    max_frames = sampling_cfg.get("max_frames", 40)
    mode = sampling_cfg.get("mode", "dynamic_fps")

    # 1. Decode video frames and apply temporal sampling + normalization
    sampler = TemporalSampler(
        source_fps=25.0,
        target_fps=target_fps,
        min_frames=min_frames,
        max_frames=max_frames,
        mode=mode,
    )

    preprocessed = preprocess_video_for_inference(
        video_path=video_path,
        sampler=sampler,
        image_size=frame_size,
        mean=mean,
        std=std,
    )

    # tensor shape is (1, 3, T, H, W)
    x = preprocessed["tensor"].to(device)
    t_frames = preprocessed["frames_used"]

    # 2. Forward pass through MC3-18 backbone and Transformer
    with torch.no_grad():
        # logits shape is (1, T, vocab_size)
        logits = model(x, padding_mask=None)

    # 3. Greedy CTC decoding: argmax -> collapse repeats -> drop blanks
    blank_idx = 0
    decoded_ids_list = ctc_greedy_decode(logits, blank_idx=blank_idx)
    decoded_ids = decoded_ids_list[0] if decoded_ids_list else []

    # 4. Map decoded IDs to gloss tokens
    decoded_tokens = [idx_to_token[tid] for tid in decoded_ids if tid in idx_to_token and idx_to_token[tid] not in ("<blank>", "<unk>")]
    predicted_sequence = " ".join(decoded_tokens) if decoded_tokens else "N/A"

    # 5. Optional Debug Mode
    debug_path = None
    if debug and debug_dir:
        logits_np = logits.squeeze(0).cpu().numpy()
        debug_path = save_debug_artifacts(
            debug_dir=debug_dir,
            video_stem=video_path.stem,
            sampled_frames_rgb=preprocessed["sampled_frames_rgb"],
            tensor_shape=tuple(x.shape),
            logits=logits_np,
            decoded_ids=decoded_ids,
            decoded_tokens=decoded_tokens,
        )

    return {
        "input_video": str(video_path),
        "frames_used": t_frames,
        "total_frames": preprocessed["total_frames"],
        "fps": preprocessed["fps"],
        "predicted_sequence": predicted_sequence,
        "decoded_ids": decoded_ids,
        "decoded_tokens": decoded_tokens,
        "debug_path": debug_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SignFlow Continuous Gloss Recognition Inference")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Path to input video (.mp4) or directory of videos")
    parser.add_argument("--checkpoint", "-c", type=Path, default=Path("artifacts/signflow_ctc/best.pt"), help="Path to trained checkpoint (.pt)")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (save sampled frames, logits, tensor shapes)")
    parser.add_argument("--debug-dir", type=Path, default=Path("artifacts/debug"), help="Directory to save debug artifacts")
    parser.add_argument("--device", type=str, default="", help="Inference device ('cpu' or 'cuda')")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, idx_to_token, ckpt_meta = load_model_from_checkpoint(args.checkpoint, device)

    # Collect video files to process (single file or batch from directory)
    input_path = args.input
    if input_path.is_file():
        video_paths = [input_path]
    elif input_path.is_dir():
        video_paths = sorted(
            [p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")]
        )
        if not video_paths:
            print(f"Error: No video files found in directory {input_path}")
            sys.exit(1)
    else:
        print(f"Error: Path does not exist: {input_path}")
        sys.exit(1)

    for vpath in video_paths:
        res = predict_single_video(
            video_path=vpath,
            model=model,
            idx_to_token=idx_to_token,
            ckpt_meta=ckpt_meta,
            device=device,
            debug=args.debug,
            debug_dir=args.debug_dir if args.debug else None,
        )

        # Standard required output format
        print(f"Input video: {res['input_video']}")
        print(f"Frames used: {res['frames_used']}")
        print(f"Predicted sequence: {res['predicted_sequence']}")

        if args.debug and res["debug_path"]:
            print(f"[Debug] Saved artifacts to: {res['debug_path']}")
        print()


if __name__ == "__main__":
    main()
