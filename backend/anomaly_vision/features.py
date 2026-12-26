"""Pretrained CNN patch feature extractor (PatchCore recipe).

Wide-ResNet50-2, layers 2 and 3, each locally averaged over a 3x3
neighbourhood, layer 3 upsampled to layer 2's grid, concatenated and
projected to a fixed dimension by adaptive average pooling.
"""
from __future__ import annotations

import os

import numpy as np
import timm
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

# timm's GitHub-hosted weights (Hugging Face is the default host; this mirror
# works where HF is unreachable).
WEIGHTS_URL = ("https://github.com/rwightman/pytorch-image-models/releases/"
               "download/v0.1-weights/wide_resnet50_racm-8234f177.pth")


def load_backbone(weights_path: str | None = None) -> torch.nn.Module:
    model = timm.create_model("wide_resnet50_2", pretrained=False,
                              features_only=True, out_indices=(2, 3))
    path = weights_path or os.environ.get("AV_BACKBONE_WEIGHTS")
    if path and os.path.exists(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
    else:
        state = torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu",
                                                   progress=False)
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"Backbone weights missing keys: {missing[:5]}")
    return model.eval()


def preprocess(images_rgb: list[np.ndarray], size: int) -> torch.Tensor:
    """List of HxWx3 uint8 RGB images -> normalized NCHW tensor at size x size."""
    import cv2
    batch = []
    for img in images_rgb:
        x = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        batch.append((x - IMAGENET_MEAN) / IMAGENET_STD)
    return torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous()


class PatchFeatureExtractor:
    def __init__(self, image_size: int = 256, embed_dim: int = 1024,
                 weights_path: str | None = None, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.image_size = image_size
        self.embed_dim = embed_dim
        # GPU if available (override with AV_DEVICE=cpu); TF32 off keeps full fp32 maths.
        self.device = torch.device(os.environ.get("AV_DEVICE")
                                   or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.backbone = load_backbone(weights_path).to(self.device)

    def with_size(self, image_size: int, embed_dim: int | None = None) -> "PatchFeatureExtractor":
        """Same network (shared, not reloaded), different input size - so products trained at different
        resolutions don't each keep their own ~270 MB copy of Wide-ResNet50 in memory."""
        if image_size == self.image_size and (embed_dim or self.embed_dim) == self.embed_dim:
            return self
        other = object.__new__(PatchFeatureExtractor)
        other.__dict__.update(self.__dict__)
        other.image_size, other.embed_dim = image_size, embed_dim or self.embed_dim
        return other

    @torch.no_grad()
    def __call__(self, images_rgb: list[np.ndarray]) -> tuple[torch.Tensor, tuple[int, int]]:
        """Returns (N, H*W, D) patch features and the (H, W) patch grid."""
        x = preprocess(images_rgb, self.image_size).to(self.device)
        f2, f3 = self.backbone(x)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        feats = torch.cat([f2, f3], dim=1)              # N, C, H, W
        n, c, h, w = feats.shape
        feats = feats.permute(0, 2, 3, 1).reshape(n, h * w, c)
        # Project C -> embed_dim by averaging adjacent channels.
        feats = F.adaptive_avg_pool1d(feats, self.embed_dim)
        return feats.cpu(), (h, w)
