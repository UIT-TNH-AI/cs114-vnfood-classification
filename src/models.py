"""Model definitions: a from-scratch CNN plus timm transfer-learning backbones."""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_block(cin: int, cout: int, drop: float = 0.0) -> nn.Sequential:
    layers = [
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    ]
    if drop > 0:
        layers.append(nn.Dropout2d(drop))
    return nn.Sequential(*layers)


class SimpleCNN(nn.Module):
    """5 conv blocks (32-64-128-256-512), global average pooling, linear head (~4.7M params)."""

    def __init__(self, num_classes: int, widths=(32, 64, 128, 256, 512), dropout: float = 0.3):
        super().__init__()
        blocks, cin = [], 3
        for i, w in enumerate(widths):
            blocks.append(_conv_block(cin, w, drop=0.1 if i >= 2 else 0.0))
            cin = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


def build_model(name: str, num_classes: int, pretrained: bool = True, drop_path: float = 0.0) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    import timm

    kwargs = {"pretrained": pretrained, "num_classes": num_classes}
    if drop_path > 0:
        kwargs["drop_path_rate"] = drop_path
    return timm.create_model(name, **kwargs)


def data_config_for(model: nn.Module, name: str, img_size: int) -> dict:
    """Return mean/std (and interpolation) matching the pretrained weights."""
    if name == "simple_cnn":
        return {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "interpolation": "bilinear"}
    import timm

    cfg = timm.data.resolve_model_data_config(model)
    return {"mean": tuple(cfg["mean"]), "std": tuple(cfg["std"]), "interpolation": cfg.get("interpolation", "bicubic")}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
