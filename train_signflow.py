"""Training script for SignFlow: Continuous ISL Recognition Prototype."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.dataset.isl_dataset import (
    BLANK_TOKEN,
    DEFAULT_MEAN,
    DEFAULT_STD,
    ISLDataset,
    build_gloss_vocab,
    load_isl_cslrt_samples,
    split_samples_signer_independent,
)
from src.dataset.temporal_sampler import TemporalSampler, pad_collate_fn
from src.models.signflow_model import SignFlowModel
from src.utils.ctc_utils import ctc_greedy_decode, levenshtein_details, tokens_to_gloss_string


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CachedFeatureDataset(Dataset):
    """Memory-efficient dataset serving pre-extracted MC3-18 spatio-temporal features."""

    def __init__(self, cached_items: List[Dict[str, Any]]) -> None:
        self.items = cached_items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def cached_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    b = len(batch)
    input_lens_list = [item["feats"].shape[0] for item in batch]
    max_t = max(input_lens_list)
    d = batch[0]["feats"].shape[1]

    padded_feats = torch.zeros((b, max_t, d), dtype=torch.float32)
    padding_mask = torch.ones((b, max_t), dtype=torch.bool)
    input_lens = torch.tensor(input_lens_list, dtype=torch.long)

    target_list: List[torch.Tensor] = []
    target_lens_list: List[int] = []
    metadata = []

    for i, item in enumerate(batch):
        t_len = item["feats"].shape[0]
        padded_feats[i, :t_len, :] = item["feats"]
        padding_mask[i, :t_len] = False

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
        "feats": padded_feats,
        "padding_mask": padding_mask,
        "input_lens": input_lens,
        "targets": targets,
        "target_lens": target_lens,
        "metadata": metadata,
    }


def precompute_dataset_features(
    dataset: ISLDataset,
    model: SignFlowModel,
    device: torch.device,
    desc: str = "Extracting Features",
) -> List[Dict[str, Any]]:
    """Pre-extract MC3-18 spatio-temporal features across dataset to accelerate training."""
    model.eval()
    cached: List[Dict[str, Any]] = []

    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc=desc):
            item = dataset[i]
            # clip: (3, T, H, W) -> add batch dim (1, 3, T, H, W)
            x = item["clip"].unsqueeze(0).to(device)
            # feats: (1, T, 512)
            feats = model.backbone(x).squeeze(0).cpu()  # (T, 512)

            cached.append({
                "feats": feats,
                "target": item["target"],
                "sentence": item["sentence"],
                "signer_id": item["signer_id"],
                "gloss_tokens": item["gloss_tokens"],
            })

    return cached


def evaluate_cached(
    model: SignFlowModel,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    idx_to_token: Dict[int, str],
    blank_idx: int,
    device: torch.device,
) -> Tuple[float, float, Dict[str, int]]:
    """Evaluate loss, TER, and edit distance statistics from cached features."""
    model.eval()
    total_loss = 0.0
    total_batches = 0

    total_subs = 0
    total_ins = 0
    total_dels = 0
    total_ref_tokens = 0

    with torch.no_grad():
        for batch in loader:
            feats = batch["feats"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            input_lens = batch["input_lens"].to(device)
            targets = batch["targets"].to(device)
            target_lens = batch["target_lens"].to(device)

            logits = model.head(feats, padding_mask=padding_mask)  # (B, T, V)
            logits_t = logits.transpose(0, 1)  # (T, B, V)
            log_probs = logits_t.log_softmax(dim=-1)

            loss = criterion(log_probs, targets, input_lens, target_lens)
            if not torch.isnan(loss) and not torch.isinf(loss):
                total_loss += loss.item()
                total_batches += 1

            decoded_batch_ids = ctc_greedy_decode(logits, blank_idx=blank_idx, input_lens=input_lens)

            offset = 0
            for i, t_len in enumerate(target_lens.tolist()):
                ref_ids = targets[offset : offset + t_len].tolist()
                offset += t_len
                hyp_ids = decoded_batch_ids[i]

                ref_tokens = [idx_to_token[tid] for tid in ref_ids if tid in idx_to_token and idx_to_token[tid] not in ("<blank>", "<unk>")]
                hyp_tokens = [idx_to_token[tid] for tid in hyp_ids if tid in idx_to_token and idx_to_token[tid] not in ("<blank>", "<unk>")]

                stats = levenshtein_details(ref_tokens, hyp_tokens)
                total_subs += stats["substitutions"]
                total_ins += stats["insertions"]
                total_dels += stats["deletions"]
                total_ref_tokens += max(1, stats["ref_len"])

    avg_loss = total_loss / max(1, total_batches)
    ter = (total_subs + total_ins + total_dels) / max(1, total_ref_tokens)

    edit_stats = {
        "substitutions": total_subs,
        "insertions": total_ins,
        "deletions": total_dels,
        "ref_tokens": total_ref_tokens,
    }
    return avg_loss, float(ter), edit_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SignFlow Continuous ISL Prototype")
    parser.add_argument("--frames-root", type=Path, default=Path("data/ISL_CSLRT_Corpus/Frames_Sentence_Level"))
    parser.add_argument("--gloss-csv", type=Path, default=Path("data/ISL_CSLRT_Corpus/corpus_csv_files/ISL Corpus sign glosses.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/signflow_ctc"))

    # Architecture configuration (suitable for NVIDIA RTX 2050 4GB)
    parser.add_argument("--image-size", type=int, default=112, help="Frame spatial resolution (112x112)")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Transformer hidden dimension")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of Transformer encoder layers")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--dim-feedforward", type=int, default=512, help="Transformer feedforward dimension")
    parser.add_argument("--dropout", type=float, default=0.1)

    # Pretrained weights & freezing
    parser.add_argument("--no-pretrained", action="store_true", help="Do not load Kinetics-400 pretrained MC3-18 weights")
    parser.add_argument("--freeze-backbone", action="store_true", default=True, help="Freeze MC3-18 backbone weights")
    parser.add_argument("--cache-features", action="store_true", default=True, help="Cache backbone features for fast multi-epoch training")

    # Temporal sampling (~6 FPS)
    parser.add_argument("--target-fps", type=float, default=6.0, help="Temporal sampling rate (~6 FPS)")
    parser.add_argument("--min-frames", type=int, default=16, help="Minimum sequence length")
    parser.add_argument("--max-frames", type=int, default=40, help="Maximum sequence length")
    parser.add_argument("--sampling-mode", choices=["dynamic_fps", "fps", "uniform"], default="dynamic_fps")

    # Training hyperparams
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    print("================================================================================")
    print("                SignFlow: Continuous ISL Recognition Prototype                  ")
    print("================================================================================")
    print(f"Frames Root:    {args.frames_root}")
    print(f"Gloss CSV:      {args.gloss_csv}")
    print(f"Output Dir:     {args.output_dir}")
    print(f"Resolution:     {args.image_size}x{args.image_size}")
    print(f"Architecture:   MC3-18 -> Transformer (L={args.num_layers}, H={args.num_heads}, D={args.hidden_dim}) -> CTC")
    print(f"Sampling:       ~{args.target_fps} FPS (min={args.min_frames}, max={args.max_frames}, mode={args.sampling_mode})")
    print(f"Pretrained MC3: {not args.no_pretrained} | Frozen: {args.freeze_backbone}")

    # 1. Load dataset samples and build vocabulary
    all_samples = load_isl_cslrt_samples(args.frames_root, args.gloss_csv)
    print(f"Total usable sequence samples collected: {len(all_samples)}")

    token_to_idx, idx_to_token = build_gloss_vocab(all_samples)
    vocab_size = len(token_to_idx)
    blank_idx = token_to_idx[BLANK_TOKEN]
    print(f"Gloss Vocabulary Size: {vocab_size} (Blank token ID: {blank_idx})")

    # 2. Signer-independent split: Train (1-5), Val (7), Test (6)
    train_samples, val_samples, test_samples = split_samples_signer_independent(
        all_samples,
        train_signers=["1", "2", "3", "4", "5"],
        val_signers=["7"],
        test_signers=["6"],
    )
    print(f"Signer Split -> Train (1-5): {len(train_samples)} | Val (7): {len(val_samples)} | Test (6): {len(test_samples)}")

    sampler = TemporalSampler(
        source_fps=25.0,
        target_fps=args.target_fps,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        mode=args.sampling_mode,
    )

    train_ds = ISLDataset(train_samples, token_to_idx, sampler, image_size=args.image_size, is_train=False)
    val_ds = ISLDataset(val_samples, token_to_idx, sampler, image_size=args.image_size, is_train=False)
    test_ds = ISLDataset(test_samples, token_to_idx, sampler, image_size=args.image_size, is_train=False)

    # 3. Device and Model Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computation Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    model = SignFlowModel(
        vocab_size=vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        pretrained_backbone=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    # 4. Feature Extraction & Caching
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_file = args.output_dir / "features_cache.pt"
    if cache_file.exists():
        print(f"\nLoading existing feature cache from: {cache_file}")
        cached_data = torch.load(cache_file, map_location="cpu")
        train_cached = cached_data["train"]
        val_cached = cached_data["val"]
        test_cached = cached_data["test"]
    else:
        print("\nExtracting MC3-18 spatio-temporal features for dataset sequences...")
        train_cached = precompute_dataset_features(train_ds, model, device, desc="MC3-18 Train (1-5)")
        val_cached = precompute_dataset_features(val_ds, model, device, desc="MC3-18 Val (7)")
        test_cached = precompute_dataset_features(test_ds, model, device, desc="MC3-18 Test (6)")
        torch.save({"train": train_cached, "val": val_cached, "test": test_cached}, cache_file)
        print(f"Saved feature cache to: {cache_file}")

    train_cached_ds = CachedFeatureDataset(train_cached)
    val_cached_ds = CachedFeatureDataset(val_cached)
    test_cached_ds = CachedFeatureDataset(test_cached)

    train_loader = DataLoader(train_cached_ds, batch_size=args.batch_size, shuffle=True, collate_fn=cached_collate_fn)
    val_loader = DataLoader(val_cached_ds, batch_size=args.batch_size, shuffle=False, collate_fn=cached_collate_fn)
    test_loader = DataLoader(test_cached_ds, batch_size=args.batch_size, shuffle=False, collate_fn=cached_collate_fn)

    # 5. CTC Loss with zero-infinity protection and AdamW Optimizer
    criterion = nn.CTCLoss(blank=blank_idx, reduction="mean", zero_infinity=True)
    trainable_params = [p for p in model.head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_ckpt_path = args.output_dir / "best.pt"
    history_json_path = args.output_dir / "signflow_history.json"

    best_val_ter = float("inf")
    history: List[Dict[str, Any]] = []

    print(f"\nStarting SignFlow Transformer + CTC training for {args.epochs} epochs...\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.head.train()
        train_loss = 0.0
        train_batches = 0

        for batch in train_loader:
            feats = batch["feats"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            input_lens = batch["input_lens"].to(device)
            targets = batch["targets"].to(device)
            target_lens = batch["target_lens"].to(device)

            optimizer.zero_grad()

            logits = model.head(feats, padding_mask=padding_mask)  # (B, T, V)
            logits_t = logits.transpose(0, 1)  # (T, B, V)
            log_probs = logits_t.log_softmax(dim=-1)

            loss = criterion(log_probs, targets, input_lens, target_lens)
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss / max(1, train_batches)

        # Validation evaluation
        val_loss, val_ter, val_edits = evaluate_cached(model, val_loader, criterion, idx_to_token, blank_idx, device)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{args.epochs} [{elapsed:.2f}s] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val TER: {val_ter:.4f} (S={val_edits['substitutions']}, I={val_edits['insertions']}, D={val_edits['deletions']})"
        )

        row = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_ter": val_ter,
            "val_substitutions": val_edits["substitutions"],
            "val_insertions": val_edits["insertions"],
            "val_deletions": val_edits["deletions"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        # Save best checkpoint
        if val_ter < best_val_ter or not best_ckpt_path.exists():
            best_val_ter = val_ter
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocabulary": {
                        "token_to_idx": token_to_idx,
                        "idx_to_token": idx_to_token,
                    },
                    "model_config": {
                        "backbone": "mc3_18",
                        "vocab_size": vocab_size,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "num_heads": args.num_heads,
                        "dim_feedforward": args.dim_feedforward,
                        "dropout": args.dropout,
                        "pretrained_backbone": not args.no_pretrained,
                    },
                    "frame_size": args.image_size,
                    "sampling_config": {
                        "strategy": "dynamic_fps",
                        "target_fps": args.target_fps,
                        "min_frames": args.min_frames,
                        "max_frames": args.max_frames,
                        "mode": args.sampling_mode,
                    },
                    "sequence_length": {
                        "min": args.min_frames,
                        "max": args.max_frames,
                    },
                    "normalization_values": {
                        "mean": list(DEFAULT_MEAN),
                        "std": list(DEFAULT_STD),
                    },
                    "best_val_ter": best_val_ter,
                    "best_epoch": epoch,
                    "signer_splits": {
                        "train": ["1", "2", "3", "4", "5"],
                        "val": ["7"],
                        "test": ["6"],
                    },
                },
                best_ckpt_path,
            )
            print(f"  >>> Saved new best SignFlow checkpoint to: {best_ckpt_path}")

    # Save training history JSON
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved full training history to: {history_json_path}")

    # Evaluate best model on test split (Signer 6)
    print("\n--- Evaluating Best Model on Test Set (Signer 6) ---")
    best_ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_ter, test_edits = evaluate_cached(model, test_loader, criterion, idx_to_token, blank_idx, device)
    print(
        f"Final Test Split (Signer 6) | "
        f"Loss: {test_loss:.4f} | "
        f"TER: {test_ter:.4f} | "
        f"Substitutions: {test_edits['substitutions']} | "
        f"Insertions: {test_edits['insertions']} | "
        f"Deletions: {test_edits['deletions']}"
    )


if __name__ == "__main__":
    main()
