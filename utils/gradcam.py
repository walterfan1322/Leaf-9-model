from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid


def find_last_conv_layer(model: nn.Module) -> Optional[nn.Module]:
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    return last_conv


def compute_gradcam(model: nn.Module, tensor: torch.Tensor, target_index: int) -> torch.Tensor:
    """Compute Grad-CAM heatmap for a single image tensor (1xCxHxW)."""
    layer = find_last_conv_layer(model)
    if layer is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM")

    activations = []
    gradients = []

    def fwd_hook(_m, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0].detach())

    h1 = layer.register_forward_hook(fwd_hook)
    h2 = layer.register_full_backward_hook(bwd_hook)

    model.eval()
    with torch.enable_grad():
        logits = model(tensor)
        loss = logits[:, target_index].sum()
        model.zero_grad(set_to_none=True)
        loss.backward()

    h1.remove()
    h2.remove()

    if not activations or not gradients:
        raise RuntimeError("Failed to capture activations/gradients for Grad-CAM")

    act = activations[-1]  # [B, C, H, W]
    grad = gradients[-1]   # [B, C, H, W]
    weights = grad.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
    cam = (weights * act).sum(dim=1, keepdim=True)  # [B, 1, H, W]
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)
    # Normalize 0-1 per image
    B = cam.shape[0]
    cam = cam.view(B, -1)
    cam_min = cam.min(dim=1, keepdim=True)[0]
    cam_max = cam.max(dim=1, keepdim=True)[0]
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-6)
    cam = cam.view(B, 1, tensor.shape[-2], tensor.shape[-1])
    return cam


def overlay_heatmap_on_image(img_tensor: torch.Tensor, cam: torch.Tensor, alpha: float = 0.4) -> torch.Tensor:
    """Overlay Grad-CAM heatmap onto an RGB image tensor in [0,1].
    img_tensor: [B, 3, H, W], cam: [B, 1, H, W]
    Returns: [B, 3, H, W]
    """
    # Create colormap (jet)
    cmap = cam.repeat(1, 3, 1, 1)
    cmap[:, 0] = torch.clamp(1.5 * cam[:, 0], 0, 1)  # R
    cmap[:, 1] = torch.clamp(cam[:, 0], 0, 1)        # G
    cmap[:, 2] = torch.clamp((1 - cam[:, 0]), 0, 1)  # B
    overlay = torch.clamp(alpha * cmap + (1 - alpha) * img_tensor, 0, 1)
    return overlay


def make_cam_grid(overlay: torch.Tensor, nrow: int = 4) -> torch.Tensor:
    return make_grid(overlay, nrow=nrow)