"""CTC decoding and evaluation utilities for SignFlow."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch


def ctc_greedy_decode(
    logits: torch.Tensor,
    blank_idx: int = 0,
    input_lens: Optional[torch.Tensor] = None,
) -> List[List[int]]:
    """Greedy CTC Decoding.

    Args:
        logits: Tensor of shape (B, T, V) or (T, B, V)
        blank_idx: Index of the blank token
        input_lens: Optional 1D tensor of valid sequence lengths (B,)

    Returns:
        List of decoded token ID lists for each sequence in the batch.
    """
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits tensor, got shape {logits.shape}")

    # If shape is (T, B, V), transpose to (B, T, V)
    if input_lens is not None and logits.size(1) == len(input_lens):
        # Shape is (T, B, V)
        logits = logits.transpose(0, 1)

    b, t, v = logits.shape
    best_paths = torch.argmax(logits, dim=-1)  # (B, T)

    decoded_batch: List[List[int]] = []
    for i in range(b):
        valid_len = int(input_lens[i].item()) if input_lens is not None else t
        seq = best_paths[i, :valid_len].tolist()

        decoded_seq: List[int] = []
        prev_token = None

        for tok in seq:
            if tok == blank_idx:
                prev_token = None
                continue
            if tok != prev_token:
                decoded_seq.append(tok)
            prev_token = tok

        decoded_batch.append(decoded_seq)

    return decoded_batch


def tokens_to_gloss_string(
    token_ids: Sequence[int],
    idx_to_token: Dict[int, str],
    skip_special: bool = True,
) -> str:
    """Convert token IDs to a space-separated gloss sequence string."""
    tokens = []
    for tid in token_ids:
        tok_str = idx_to_token.get(int(tid), "<unk>")
        if skip_special and tok_str in ("<blank>", "<unk>"):
            continue
        tokens.append(tok_str)
    return " ".join(tokens)


def levenshtein_details(ref: Sequence[Any], hyp: Sequence[Any]) -> Dict[str, Any]:
    """Compute exact Levenshtein distance with S, I, D breakdown using DP traceback.

    Returns:
        dict containing:
            substitutions: int
            insertions: int
            deletions: int
            distance: int (S + I + D)
            ref_len: int
            ter: float
    """
    n = len(ref)
    m = len(hyp)

    # dp[i][j] stores (cost, op)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # deletion
                    dp[i][j - 1] + 1,      # insertion
                    dp[i - 1][j - 1] + 1,  # substitution
                )

    # Traceback to count substitutions, insertions, deletions
    i = n
    j = m
    subs = 0
    ins = 0
    dels = 0

    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ins += 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            # Fallback
            if i > 0:
                i -= 1
                dels += 1
            elif j > 0:
                j -= 1
                ins += 1

    dist = subs + ins + dels
    ref_len = max(1, n)
    ter = dist / ref_len

    return {
        "substitutions": subs,
        "insertions": ins,
        "deletions": dels,
        "distance": dist,
        "ref_len": n,
        "ter": float(ter),
    }
