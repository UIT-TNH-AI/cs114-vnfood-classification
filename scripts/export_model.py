"""Run on Colab after training: export a slim fp16 checkpoint for the Streamlit demo.

    python scripts/export_model.py --run effnetv2s
writes MyDrive/CS114-VNFood/export/<run>.pt  ({model, classes, img_size, mean, std, interpolation, state_dict})
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import build_model, data_config_for  # noqa: E402

DRIVE = Path(os.environ.get("VNFOOD_DRIVE", "/content/drive/MyDrive/CS114-VNFood"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    ck = torch.load(DRIVE / "runs" / a.run / "best.pt", map_location="cpu", weights_only=False)
    cfg, classes = ck["cfg"], ck["classes"]
    model = build_model(cfg["model"], len(classes), pretrained=False)
    model.load_state_dict(ck["model"])
    dcfg = data_config_for(model, cfg["model"], cfg["img_size"])
    out = DRIVE / "export" / f"{a.run}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": cfg["model"], "classes": classes, "img_size": cfg["img_size"], **dcfg,
        "val_acc": ck.get("val_acc"), "state_dict": {k: v.half() for k, v in model.state_dict().items()},
    }, out)
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
