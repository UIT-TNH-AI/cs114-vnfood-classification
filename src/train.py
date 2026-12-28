"""Train one model from a YAML config. Resumable (Colab can disconnect): rerun the same command.

Usage (on the Colab VM):
    python -m src.train --config configs/effnetv2s.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data import FoodDataset, build_transforms
from src.evaluate import predict, summarize
from src.models import build_model, count_params, data_config_for

DRIVE_ROOT = os.environ.get("VNFOOD_DRIVE", "/content/drive/MyDrive/CS114-VNFood")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--splits", default=f"{DRIVE_ROOT}/data/splits.csv")
    p.add_argument("--data-root", default=os.environ.get("VNFOOD_DATA", "/content/data/30VNFoods_r384"),
                   help="local (downsized) copy on the VM, see scripts/resize_cache.py")
    p.add_argument("--out-root", default=f"{DRIVE_ROOT}/runs")
    p.add_argument("--run-name", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--limit", type=int, default=0, help="smoke test: use only N images per split")
    return p.parse_args()


def remap_paths(df: pd.DataFrame, data_root: str) -> pd.DataFrame:
    """splits.csv stores paths relative to the dataset root; make them absolute on this VM."""
    df = df.copy()
    df["path"] = df["path"].map(lambda p: p if os.path.isabs(p) else os.path.join(data_root, p))
    return df


def cosine_lr(step: int, total: int, warmup: int, base: float, min_ratio: float = 0.01) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["epochs"] = args.epochs
    run_name = args.run_name or cfg["name"]
    out = Path(args.out_root) / run_name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")

    torch.manual_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = None
    if device.type == "cuda":
        # bf16 needs Ampere+ (sm80); T4 (sm75) reports bf16 via emulation but cuDNN convs fail -> use fp16 there
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    df = remap_paths(pd.read_csv(args.splits), args.data_root)
    classes = sorted(df.label.unique())
    if args.limit:
        df = pd.concat([g.sample(min(len(g), args.limit), random_state=0) for _, g in df.groupby("split")])

    model = build_model(cfg["model"], len(classes), pretrained=cfg.get("pretrained", True), drop_path=cfg.get("drop_path", 0.0))
    dcfg = data_config_for(model, cfg["model"], cfg["img_size"])
    model = model.to(device).to(memory_format=torch.channels_last)
    print(f"model={cfg['model']} params={count_params(model)/1e6:.2f}M classes={len(classes)} device={device} amp={amp_dtype}")

    tf_train = build_transforms(cfg["img_size"], dcfg["mean"], dcfg["std"], dcfg["interpolation"], train=True, aug=cfg.get("aug", "trivial"))
    tf_eval = build_transforms(cfg["img_size"], dcfg["mean"], dcfg["std"], dcfg["interpolation"], train=False)
    nw = min(os.cpu_count() or 2, 12)
    def mk(split, tf, shuffle):
        ds = FoodDataset(df[df.split == split], classes, tf)
        return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=shuffle, num_workers=nw, pin_memory=True,
                          drop_last=shuffle and len(ds) >= 2 * cfg["batch_size"], persistent_workers=nw > 0)
    dl_train, dl_val = mk("train", tf_train, True), mk("val", tf_eval, False)
    print({s: int((df.split == s).sum()) for s in ("train", "val", "test")})

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.05))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.1))
    steps_per_epoch = len(dl_train)
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg.get("warmup_epochs", 1) * steps_per_epoch

    start_epoch, best_acc, bad_epochs, history = 0, 0.0, 0, []
    last_ckpt = out / "last.pt"
    if last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best_acc, bad_epochs, history = ck["epoch"] + 1, ck["best_acc"], ck["bad_epochs"], ck["history"]
        print(f"resumed from epoch {start_epoch}, best_val_acc={best_acc:.4f}")

    patience = cfg.get("patience", 5)
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0, run_loss, run_correct, seen = time.time(), 0.0, 0, 0
        for i, (x, y) in enumerate(dl_train):
            step = epoch * steps_per_epoch + i
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total_steps, warmup_steps, cfg["lr"])
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
                loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            scaler.step(opt); scaler.update()
            run_loss += loss.item() * y.size(0)
            run_correct += (logits.argmax(1) == y).sum().item()
            seen += y.size(0)

        probs, targets = predict(model, dl_val, device, amp_dtype)
        val_loss = float(nn.functional.nll_loss(torch.log(torch.tensor(probs).clamp_min(1e-8)), torch.tensor(targets)))
        val_acc = float((probs.argmax(1) == targets).mean())
        rec = {"epoch": epoch + 1, "train_loss": run_loss / seen, "train_acc": run_correct / seen,
               "val_loss": val_loss, "val_acc": val_acc, "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        if val_acc > best_acc:
            best_acc, bad_epochs = val_acc, 0
            torch.save({"model": model.state_dict(), "classes": classes, "cfg": cfg, "epoch": epoch + 1, "val_acc": val_acc}, out / "best.pt")
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "best_acc": best_acc, "bad_epochs": bad_epochs, "history": history}, last_ckpt)
        if bad_epochs >= patience:
            print(f"early stop at epoch {epoch + 1}")
            break

    # Final test evaluation with the best checkpoint
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    test_df = df[df.split == "test"]
    dl_test = mk("test", tf_eval, False)
    probs, targets = predict(model, dl_test, device, amp_dtype)
    rel = [os.path.relpath(p, args.data_root) for p in test_df.path]
    metrics = summarize(probs, targets, classes, out, paths=rel, tag="test")
    metrics.update({"best_val_acc": best_acc, "best_epoch": best["epoch"], "params_M": round(count_params(model) / 1e6, 2)})
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    _plot_history(history, out / "curves.png")
    print("TEST", json.dumps(metrics))


def _plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="val"); ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(h.epoch, h.train_acc, label="train"); ax[1].plot(h.epoch, h.val_acc, label="val"); ax[1].set_title("accuracy"); ax[1].legend()
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
