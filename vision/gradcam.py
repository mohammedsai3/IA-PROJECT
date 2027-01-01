"""Grad-CAM (F3) : carte de chaleur superposée à l'image analysée."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Calcule une carte Grad-CAM pour une image et une classe.

    Usage :
        cam = GradCAM(model, find_last_conv(model)[1])
        heat, idx = cam(tensor)
        cam.remove()  # toujours retirer les hooks à la fin
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._h1 = target_layer.register_forward_hook(self._forward)
        self._h2 = target_layer.register_full_backward_hook(self._backward)

    def _forward(self, module, inputs, output):
        self.activations = output.detach()

    def _backward(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, tensor: torch.Tensor, class_idx: int | None = None):
        """Retourne (carte entre 0 et 1, indices), carte de forme (H, W)."""
        self.model.zero_grad(set_to_none=True)
        self.model.eval()
        tensor = tensor.detach().clone().requires_grad_(True)
        logits = self.model(tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[0, class_idx]
        score.backward()

        acts = self.activations[0]      # (C, H, W)
        grads = self.gradients[0]       # (C, H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)  # importance de chaque canal
        cam = F.relu((weights * acts).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), class_idx

    def remove(self):
        self._h1.remove()
        self._h2.remove()


def overlay_cam(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Superpose la carte Grad-CAM (rouge = zone importante) sur l'image."""
    from matplotlib import colormaps

    image = image.convert("RGB")
    cam_img = Image.fromarray((cam * 255).astype("uint8")).resize(image.size, Image.BILINEAR)
    cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0
    heat = (colormaps["jet"](cam_norm)[..., :3] * 255).astype("uint8")
    base = np.asarray(image, dtype=np.float32)
    blended = (1 - alpha) * base + alpha * heat.astype(np.float32)
    return Image.fromarray(blended.clip(0, 255).astype("uint8"))
