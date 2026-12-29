"""Run on Colab after training: export a slim fp16 checkpoint for the Streamlit demo.

    python scripts/export_model.py --run effnetv2s
writes MyDrive/CS114-VNFood/export/<run>.pt  ({model, classes, img_size, mean, std, interpolation, state_dict})
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import build_model, count_params, data_config_for  # noqa: E402

DRIVE = Path(os.environ.get("VNFOOD_DRIVE", "/content/drive/MyDrive/CS114-VNFood"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-name", default=None, help="output filename stem (defaults to --run)")
    a = ap.parse_args()
    run_dir = DRIVE / "runs" / a.run
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg, classes = ck["cfg"], ck["classes"]
    model = build_model(cfg["model"], len(classes), pretrained=False)
    model.load_state_dict(ck["model"])
    dcfg = data_config_for(model, cfg["model"], cfg["img_size"])
    metrics_file = run_dir / "test_metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    out = DRIVE / "export" / f"{a.out_name or a.run}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "run": a.run,
        "model": cfg["model"],
        "classes": classes,
        "img_size": cfg["img_size"],
        **dcfg,
        "epoch": ck.get("epoch"),
        "val_acc": ck.get("val_acc"),
        "test_acc": metrics.get("accuracy"),
        "top5_acc": metrics.get("top5_accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "params_M": round(count_params(model) / 1e6, 2),
        "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()},
    }, out)
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB) test_acc={metrics.get('accuracy')}")


if __name__ == "__main__":
    main()
