"""Evaluation script for SignFlow continuous ISL gloss recognition.

Evaluates test/validation/train signer splits and reports:
- Signer split breakdown
- Reference sequence vs Predicted sequence
- Token Error Rate (TER / WER)
- Substitutions, Insertions, Deletions
- Comparison with the existing ResNet-18 + BiLSTM + CTC baseline
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset.isl_dataset import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    ISLDataset,
    load_isl_cslrt_samples,
    split_samples_signer_independent,
)
from src.dataset.temporal_sampler import TemporalSampler, pad_collate_fn
from src.models.signflow_model import SignFlowModel
from src.utils.ctc_utils import ctc_greedy_decode, levenshtein_details, tokens_to_gloss_string


def load_signflow_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[SignFlowModel, Dict[int, str], Dict[str, Any]]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("model_config", {})
    vocab = ckpt.get("vocabulary", {})
    idx_to_token = {int(k): v for k, v in vocab.get("idx_to_token", {}).items()}
    token_to_idx = vocab.get("token_to_idx", {})

    model = SignFlowModel(
        vocab_size=cfg.get("vocab_size", len(token_to_idx)),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_layers=cfg.get("num_layers", 2),
        num_heads=cfg.get("num_heads", 4),
        dim_feedforward=cfg.get("dim_feedforward", 512),
        dropout=cfg.get("dropout", 0.1),
        pretrained_backbone=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    return model, idx_to_token, ckpt


def evaluate_split(
    model: SignFlowModel,
    loader: DataLoader,
    idx_to_token: Dict[int, str],
    device: torch.device,
    split_name: str,
    max_print_samples: int = 10,
) -> Dict[str, Any]:
    total_subs = 0
    total_ins = 0
    total_dels = 0
    total_ref_tokens = 0
    sample_records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            clips = batch["clips"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            input_lens = batch["input_lens"].to(device)
            targets = batch["targets"].to(device)
            target_lens = batch["target_lens"].to(device)
            metadata = batch["metadata"]

            logits = model(clips, padding_mask=padding_mask)
            decoded_batch = ctc_greedy_decode(logits, blank_idx=0, input_lens=input_lens)

            offset = 0
            for i, t_len in enumerate(target_lens.tolist()):
                ref_ids = targets[offset : offset + t_len].tolist()
                offset += t_len
                hyp_ids = decoded_batch[i]

                ref_tokens = [idx_to_token.get(tid, "<unk>") for tid in ref_ids if idx_to_token.get(tid) not in ("<blank>", "<unk>")]
                hyp_tokens = [idx_to_token.get(tid, "<unk>") for tid in hyp_ids if idx_to_token.get(tid) not in ("<blank>", "<unk>")]

                ref_str = " ".join(ref_tokens)
                hyp_str = " ".join(hyp_tokens) if hyp_tokens else "[EMPTY]"

                stats = levenshtein_details(ref_tokens, hyp_tokens)
                total_subs += stats["substitutions"]
                total_ins += stats["insertions"]
                total_dels += stats["deletions"]
                total_ref_tokens += max(1, stats["ref_len"])

                sample_records.append({
                    "signer_id": metadata[i]["signer_id"],
                    "reference": ref_str,
                    "predicted": hyp_str,
                    "ter": stats["ter"],
                    "subs": stats["substitutions"],
                    "ins": stats["insertions"],
                    "dels": stats["deletions"],
                })

    global_ter = (total_subs + total_ins + total_dels) / max(1, total_ref_tokens)

    print(f"\n=======================================================")
    print(f"  Split Evaluation: {split_name}")
    print(f"=======================================================")
    print(f"Total Sequences Evaluated: {len(sample_records)}")
    print(f"Total Reference Tokens:   {total_ref_tokens}")
    print(f"Substitutions:             {total_subs}")
    print(f"Insertions:                {total_ins}")
    print(f"Deletions:                 {total_dels}")
    print(f"Overall Token Error Rate:  {global_ter:.4f} ({global_ter * 100:.2f}%)")
    print(f"-------------------------------------------------------")
    print(f"Sample Predictions (showing up to {max_print_samples}):")
    for s in sample_records[:max_print_samples]:
        print(f"  [Signer {s['signer_id']}]")
        print(f"    Reference: {s['reference']}")
        print(f"    Predicted: {s['predicted']}")
        print(f"    TER: {s['ter']:.2f} (S={s['subs']}, I={s['ins']}, D={s['dels']})")

    return {
        "split": split_name,
        "num_samples": len(sample_records),
        "total_ref_tokens": total_ref_tokens,
        "substitutions": total_subs,
        "insertions": total_ins,
        "deletions": total_dels,
        "token_error_rate": global_ter,
        "sample_records": sample_records,
    }


def compare_with_baseline(signflow_results: Dict[str, Any]) -> None:
    """Print comparative table against existing ResNet-18 + BiLSTM + CTC baseline."""
    baseline_history_path = Path("../Sign-Language-Recognition/artifacts/ctc/ctc_history.json")
    baseline_stats = None

    if baseline_history_path.exists():
        try:
            with open(baseline_history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
                if history:
                    baseline_stats = history[-1]
        except Exception:
            pass

    print("\n================================================================================")
    print("           Architecture Comparison: Baseline vs SignFlow Reduced                ")
    print("================================================================================")
    print(f"{'Feature':<26} | {'Baseline (ResNet18 + BiLSTM)':<27} | {'SignFlow (MC3-18 + Transformer)':<27}")
    print("-" * 88)
    print(f"{'Visual Backbone':<26} | {'ResNet-18 (2D per frame)':<27} | {'MC3-18 (3D Mixed Spatio-Temporal)':<27}")
    print(f"{'Temporal Model':<26} | {'2-layer BiLSTM':<27} | {'2-layer Transformer Encoder':<27}")
    print(f"{'Attention Mechanism':<26} | {'None (Recurrent)':<27} | {'Multi-Head Self-Attention (4H)':<27}")
    print(f"{'Temporal Sampling':<26} | {'Static linspace':<27} | {'~6 FPS Dynamic Stride':<27}")
    print(f"{'Input Resolution':<26} | {'160x160':<27} | {'112x112 (RTX 2050 4GB Optimized)':<27}")
    print(f"{'Loss Function':<26} | {'PyTorch CTCLoss':<27} | {'PyTorch CTCLoss (zero_infinity)':<27}")
    print(f"{'Decoding':<26} | {'Greedy CTC Decode':<27} | {'Greedy CTC Decode':<27}")
    print(f"{'Split Validation':<26} | {'Signer 7':<27} | {'Signer 7':<27}")
    print(f"{'Split Test':<26} | {'Signer 6':<27} | {'Signer 6':<27}")

    if baseline_stats:
        b_val_ter = baseline_stats.get("val_token_error_rate", float("nan"))
        sf_val_ter = signflow_results.get("token_error_rate", float("nan"))
        print(f"{'Validation TER':<26} | {f'{b_val_ter:.4f}':<27} | {f'{sf_val_ter:.4f}':<27}")
    print("================================================================================\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SignFlow Model on Signer Splits")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/signflow_ctc/best.pt"))
    parser.add_argument("--frames-root", type=Path, default=Path("data/ISL_CSLRT_Corpus/Frames_Sentence_Level"))
    parser.add_argument("--gloss-csv", type=Path, default=Path("data/ISL_CSLRT_Corpus/corpus_csv_files/ISL Corpus sign glosses.csv"))
    parser.add_argument("--split", choices=["test", "val", "all"], default="test", help="Which split to evaluate")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, idx_to_token, ckpt_meta = load_signflow_checkpoint(args.checkpoint, device)
    token_to_idx = {v: k for k, v in idx_to_token.items()}

    all_samples = load_isl_cslrt_samples(args.frames_root, args.gloss_csv)
    train_s, val_s, test_s = split_samples_signer_independent(all_samples)

    sampling_cfg = ckpt_meta.get("sampling_config", {})
    sampler = TemporalSampler(
        target_fps=sampling_cfg.get("target_fps", 6.0),
        min_frames=sampling_cfg.get("min_frames", 16),
        max_frames=sampling_cfg.get("max_frames", 40),
        mode=sampling_cfg.get("mode", "dynamic_fps"),
    )
    frame_size = ckpt_meta.get("frame_size", 112)

    results = {}
    if args.split in ("val", "all"):
        val_ds = ISLDataset(val_s, token_to_idx, sampler, image_size=frame_size, is_train=False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=pad_collate_fn)
        results["val"] = evaluate_split(model, val_loader, idx_to_token, device, "Validation Split (Signer 7)")

    if args.split in ("test", "all"):
        test_ds = ISLDataset(test_s, token_to_idx, sampler, image_size=frame_size, is_train=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=pad_collate_fn)
        results["test"] = evaluate_split(model, test_loader, idx_to_token, device, "Test Split (Signer 6)")

    # Print baseline comparison
    target_res = results.get("test", results.get("val", {}))
    compare_with_baseline(target_res)


if __name__ == "__main__":
    main()
