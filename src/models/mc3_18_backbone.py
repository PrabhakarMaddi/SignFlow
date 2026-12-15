"""MC3-18 3D CNN Backbone for SignFlow."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
import torchvision.models.video as video_models


class MC3Backbone(nn.Module):
    """MC3-18 Spatio-Temporal 3D CNN Feature Extractor.

    Paper & Architecture Details:
    - Mixed 3D/2D Convolutions (MC3): uses 3D convolutions in earlier layers to capture
      spatio-temporal dynamics (motion and transitions) and 2D convolutions in later layers.
    - Preserves temporal dimension T across all 4 residual stages.
    - Spatially pools (H x W) to 1x1, producing a sequence of feature vectors (B, T, 512).
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze: bool = False,
        custom_weights_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.pretrained = pretrained
        self.freeze = freeze
        self.out_dim = 512

        # 1. Attempt to load weights
        mc3 = None
        if custom_weights_path and Path(custom_weights_path).exists():
            mc3 = video_models.mc3_18(weights=None)
            state_dict = torch.load(custom_weights_path, map_location="cpu")
            mc3.load_state_dict(state_dict)
            print(f"[MC3Backbone] Loaded weights from custom path: {custom_weights_path}")
        elif pretrained:
            try:
                # Primary: torchvision Kinetics-400 pretrained weights
                weights = video_models.MC3_18_Weights.KINETICS400_V1
                mc3 = video_models.mc3_18(weights=weights)
                print("[MC3Backbone] Successfully loaded pretrained MC3-18 Kinetics-400 weights.")
            except Exception as e:
                # Check torch cache directly
                cache_pth = Path(torch.hub.get_dir()) / "checkpoints" / "mc3_18-a90a0ba3.pth"
                if cache_pth.exists():
                    mc3 = video_models.mc3_18(weights=None)
                    state_dict = torch.load(cache_pth, map_location="cpu")
                    mc3.load_state_dict(state_dict)
                    print(f"[MC3Backbone] Loaded pretrained MC3-18 from cache: {cache_pth}")
                else:
                    raise RuntimeError(
                        f"Offline Error: Could not download or locate MC3-18 pretrained weights ({e}). "
                        f"To train from scratch without pretrained weights, set pretrained=False. "
                        f"SignFlow will never silently substitute another model."
                    ) from e
        else:
            mc3 = video_models.mc3_18(weights=None)
            print("[MC3Backbone] Initialized MC3-18 backbone from scratch (pretrained=False).")

        # Keep convolutional stages: stem, layer1, layer2, layer3, layer4
        self.stem = mc3.stem
        self.layer1 = mc3.layer1
        self.layer2 = mc3.layer2
        self.layer3 = mc3.layer3
        self.layer4 = mc3.layer4

        if freeze:
            for p in self.parameters():
                p.requires_grad = False
            print("[MC3Backbone] Backbone parameters frozen.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for video clips.

        Args:
            x: Tensor of shape (B, C, T, H, W)
        Returns:
            features: Tensor of shape (B, T, 512)
        """
        # x: (B, C, T, H, W)
        out = self.stem(x)    # -> (B, 64, T, H/2, W/2)
        out = self.layer1(out) # -> (B, 64, T, H/2, W/2)
        out = self.layer2(out) # -> (B, 128, T, H/4, W/4)
        out = self.layer3(out) # -> (B, 256, T, H/8, W/8)
        out = self.layer4(out) # -> (B, 512, T, H/16, W/16)

        # Global spatial average pooling over H' and W' (dimensions -2, -1)
        # out: (B, 512, T)
        feats = out.mean(dim=(-2, -1))

        # Permute to (B, T, 512) for temporal modeling
        feats = feats.permute(0, 2, 1)
        return feats
