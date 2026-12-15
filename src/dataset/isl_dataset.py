"""ISL-CSLRT dataset loader and preprocessor for continuous sign recognition."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.dataset.temporal_sampler import TemporalSampler

BLANK_TOKEN = "<blank>"
UNK_TOKEN = "<unk>"
BLANK_ID = 0
UNK_ID = 1

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Default ImageNet normalization values
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


@dataclass
class SequenceSample:
    """A continuous ISL sentence sequence."""
    sentence: str
    signer_id: str
    frame_paths: List[Path]
    gloss_tokens: List[str]


def clean_sentence_key(text: str) -> str:
    """Normalize sentence string for robust matching across folder names and CSV."""
    text = text.lower().strip()
    # remove punctuation and consecutive whitespace
    text = re.sub(r"[^a-z0-9]", "", text)
    return text


def clean_gloss_text(raw_gloss: str) -> List[str]:
    """Clean sign gloss text into ordered uppercase tokens."""
    # Remove commas, brackets, etc.
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", raw_gloss.upper())
    tokens = [t.strip() for t in cleaned.split() if t.strip()]
    return tokens


def load_gloss_mapping(csv_path: Optional[Path]) -> Dict[str, List[str]]:
    """Loads mapping from normalized sentence to sign gloss tokens from CSV."""
    mapping: Dict[str, List[str]] = {}
    if not csv_path or not csv_path.exists():
        return mapping

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return mapping

        for row in reader:
            if len(row) >= 2:
                sent = row[0].strip()
                gloss_str = row[1].strip()
                key = clean_sentence_key(sent)
                tokens = clean_gloss_text(gloss_str)
                if key and tokens:
                    mapping[key] = tokens

    return mapping


def _frame_sort_key(path: Path) -> Tuple[int, str]:
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    numeric = int(digits) if digits else -1
    return numeric, stem.lower()


def load_isl_cslrt_samples(
    frames_root: Path,
    gloss_csv: Optional[Path] = None,
) -> List[SequenceSample]:
    """Scan Frames_Sentence_Level directory and load all usable frame sequences."""
    if not frames_root.exists():
        raise FileNotFoundError(f"Frames root not found: {frames_root}")

    gloss_map = load_gloss_mapping(gloss_csv) if gloss_csv else {}
    samples: List[SequenceSample] = []

    for sentence_dir in sorted(frames_root.iterdir()):
        if not sentence_dir.is_dir():
            continue

        raw_sentence = sentence_dir.name.strip()
        cleaned_key = clean_sentence_key(raw_sentence)

        # Look up gloss sequence from CSV if available, otherwise tokenize sentence words as fallback
        if cleaned_key in gloss_map:
            gloss_tokens = gloss_map[cleaned_key]
        else:
            gloss_tokens = clean_gloss_text(raw_sentence)

        if not gloss_tokens:
            gloss_tokens = [UNK_TOKEN]

        for signer_dir in sorted(sentence_dir.iterdir()):
            if not signer_dir.is_dir():
                continue

            signer_id = signer_dir.name.strip()
            frame_files = [
                p for p in signer_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            frame_files = sorted(frame_files, key=_frame_sort_key)

            if len(frame_files) >= 2:
                samples.append(
                    SequenceSample(
                        sentence=raw_sentence,
                        signer_id=signer_id,
                        frame_paths=frame_files,
                        gloss_tokens=gloss_tokens,
                    )
                )

    return samples


def build_gloss_vocab(samples: Sequence[SequenceSample]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build vocabulary from all dataset gloss tokens.

    Index 0 is reserved for CTC BLANK_TOKEN (<blank>).
    Index 1 is reserved for UNK_TOKEN (<unk>).
    All gloss tokens are assigned ascending integer indices.
    """
    token_set = set()
    for s in samples:
        for t in s.gloss_tokens:
            if t not in (BLANK_TOKEN, UNK_TOKEN):
                token_set.add(t)

    sorted_tokens = sorted(token_set)
    vocab = [BLANK_TOKEN, UNK_TOKEN] + sorted_tokens

    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    idx_to_token = {idx: tok for idx, tok in enumerate(vocab)}

    return token_to_idx, idx_to_token


def split_samples_signer_independent(
    samples: Sequence[SequenceSample],
    train_signers: Sequence[str] = ("1", "2", "3", "4", "5"),
    val_signers: Sequence[str] = ("7",),
    test_signers: Sequence[str] = ("6",),
) -> Tuple[List[SequenceSample], List[SequenceSample], List[SequenceSample]]:
    """Signer-independent splits strictly following requirements:

    - Train: signers 1-5
    - Validation: signer 7
    - Test: signer 6
    """
    train_set = set(str(s) for s in train_signers)
    val_set = set(str(s) for s in val_signers)
    test_set = set(str(s) for s in test_signers)

    train_samples: List[SequenceSample] = []
    val_samples: List[SequenceSample] = []
    test_samples: List[SequenceSample] = []

    for s in samples:
        sid = str(s.signer_id)
        if sid in train_set:
            train_samples.append(s)
        elif sid in val_set:
            val_samples.append(s)
        elif sid in test_set:
            test_samples.append(s)
        else:
            # If signer not in specified sets, default to train
            train_samples.append(s)

    return train_samples, val_samples, test_samples


class ISLDataset(Dataset):
    """PyTorch Dataset for continuous ISL sequence processing."""

    def __init__(
        self,
        samples: Sequence[SequenceSample],
        token_to_idx: Dict[str, int],
        temporal_sampler: TemporalSampler,
        image_size: int = 112,
        is_train: bool = False,
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
    ) -> None:
        self.samples = list(samples)
        self.token_to_idx = token_to_idx
        self.sampler = temporal_sampler
        self.image_size = image_size
        self.is_train = is_train
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_and_preprocess_frame(self, path: Path) -> np.ndarray:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.size != (self.image_size, self.image_size):
                rgb = rgb.resize((self.image_size, self.image_size), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0

        # arr is (H, W, 3) -> transpose to (3, H, W)
        arr = np.transpose(arr, (2, 0, 1))

        # Data augmentation during training
        if self.is_train:
            # Subtle random horizontal flip with low prob (note: sign language has chirality, so 20% max or omitted)
            if np.random.rand() < 0.2:
                arr = arr[:, :, ::-1].copy()
            # Random brightness scaling [0.9, 1.1]
            if np.random.rand() < 0.5:
                factor = np.random.uniform(0.9, 1.1)
                arr = np.clip(arr * factor, 0.0, 1.0)

        # Normalize with ImageNet mean and std
        arr = (arr - self.mean) / self.std
        return arr

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        n_frames = len(sample.frame_paths)
        target_len = len(sample.gloss_tokens)

        indices = self.sampler.sample_indices(
            n_frames=n_frames,
            target_len=target_len,
            is_train=self.is_train,
        )

        # Load sampled frames: list of (3, H, W)
        frames = [self._load_and_preprocess_frame(sample.frame_paths[i]) for i in indices]
        # Stack into (3, T, H, W) for 3D CNN (C, T, H, W)
        # np.stack along axis 1 gives (C, T, H, W)
        clip_np = np.stack(frames, axis=1)
        clip = torch.from_numpy(clip_np)

        unk_id = self.token_to_idx.get(UNK_TOKEN, UNK_ID)
        target_ids = [self.token_to_idx.get(tok, unk_id) for tok in sample.gloss_tokens]
        target = torch.tensor(target_ids, dtype=torch.long)

        return {
            "clip": clip,  # (3, T, H, W)
            "target": target,
            "sentence": sample.sentence,
            "signer_id": sample.signer_id,
            "gloss_tokens": sample.gloss_tokens,
        }
