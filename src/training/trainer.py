"""Resumable, AMP-enabled training pipeline for Baseline U-Net and Multimodal U-Net."""

from __future__ import annotations

import os

# Prevent OpenBLAS/OMP worker thread explosion & memory allocation failures on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("GDAL_NUM_THREADS", "1")

import argparse
import json
import platform
import random
import shutil
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from models.multimodal_unet import MultimodalUNet
from models.unet_baseline import UNetBaseline
from src.data.torch_dataset import SEN12MSCRDataset
from src.preprocessing.normalization import MultimodalNormalizer, NormalizationConfig
from src.training.losses import CompositeReconstructionLoss
from src.utils.paths import (
    CHECKPOINTS_DIR,
    EXPERIMENTS_DIR,
    PROJECT_ROOT,
    ensure_dirs,
    get_logger,
)

logger = get_logger("trainer")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict) -> torch.nn.Module:
    model_type = cfg["model"]["type"]
    if model_type == "baseline":
        return UNetBaseline(
            in_channels=int(cfg["model"].get("in_channels", 13)),
            out_channels=int(cfg["model"].get("out_channels", 13)),
            base_channels=int(cfg["model"].get("base_channels", 32)),
        )
    if model_type == "multimodal":
        return MultimodalUNet(
            optical_channels=int(cfg["model"].get("optical_channels", 13)),
            sar_channels=int(cfg["model"].get("sar_channels", 2)),
            out_channels=int(cfg["model"].get("out_channels", 13)),
            opt_base=int(cfg["model"].get("opt_base", 32)),
            sar_base=int(cfg["model"].get("sar_base", 16)),
        )
    raise ValueError(f"Unknown model type: {model_type!r}")


def _forward_batch(
    model: torch.nn.Module, model_type: str, batch: dict, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    cloudy = batch["cloudy_s2"].to(device, non_blocking=True)
    clear = batch["clear_s2"].to(device, non_blocking=True)
    if model_type == "baseline":
        pred = model(cloudy)
    elif model_type == "multimodal":
        sar = batch["sar"].to(device, non_blocking=True)
        pred = model(cloudy, sar)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    return pred, clear


def run_training(config_path: Path, resume: bool = False) -> dict:
    """Train or resume a model defined by `config_path`."""
    ensure_dirs()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_id = cfg["experiment_id"]
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    exp_dir = EXPERIMENTS_DIR / exp_id
    ckpt_dir = CHECKPOINTS_DIR / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    file_logger = get_logger(f"trainer.{exp_id}", exp_dir / "train.log")

    norm_path = PROJECT_ROOT / cfg["data"]["norm_config"]
    norm_cfg = NormalizationConfig.load(norm_path)
    normalizer = MultimodalNormalizer(norm_cfg)

    train_csv = PROJECT_ROOT / cfg["data"]["train_csv"]
    val_csv = PROJECT_ROOT / cfg["data"]["val_csv"]
    processed_dir = PROJECT_ROOT / cfg["data"].get("processed_dir", "datasets/processed")

    model_type = cfg["model"]["type"]
    load_sar = model_type == "multimodal"

    train_ds = SEN12MSCRDataset(
        train_csv,
        normalizer=normalizer,
        processed_dir=processed_dir,
        augment=bool(cfg["data"].get("augment", True)),
        load_sar=load_sar,
        seed=seed,
    )
    val_ds = SEN12MSCRDataset(
        val_csv,
        normalizer=normalizer,
        processed_dir=processed_dir,
        augment=False,
        load_sar=load_sar,
        seed=seed,
    )

    train_cfg = cfg["training"]
    batch_size = int(train_cfg.get("batch_size", 8))
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    epochs = int(train_cfg.get("epochs", 15))
    num_workers = int(train_cfg.get("num_workers", 0))
    lr = float(train_cfg.get("lr", 4e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 5))
    use_amp_cfg = bool(train_cfg.get("use_amp", True))

    use_cuda = torch.cuda.is_available() and not bool(train_cfg.get("force_cpu", False))
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = use_cuda and use_amp_cfg

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    model = build_model(cfg).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    loss_cfg = cfg.get("loss", {})
    criterion = CompositeReconstructionLoss(
        normalizer=normalizer,
        l1_weight=float(loss_cfg.get("l1_weight", 1.0)),
        mse_weight=float(loss_cfg.get("mse_weight", 0.25)),
        sam_weight=float(loss_cfg.get("sam_weight", 0.10)),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(train_cfg.get("min_lr", 1e-6))
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_amp)

    latest_ckpt = ckpt_dir / "latest_checkpoint.pt"
    best_ckpt = ckpt_dir / "best_checkpoint.pt"

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict] = []

    if resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        file_logger.info(
            "Resumed %s from epoch %d (best_val_loss=%.5f)",
            exp_id,
            start_epoch - 1,
            best_val_loss,
        )

    file_logger.info(
        "Starting %s | device=%s | amp=%s | params=%d | train=%d | val=%d | batch=%dx%d | workers=%d",
        exp_id,
        device,
        use_amp,
        num_params,
        len(train_ds),
        len(val_ds),
        batch_size,
        grad_accum,
        num_workers,
    )
    for h in file_logger.handlers:
        h.flush()

    run_start_time = time.perf_counter()
    max_vram_mb = 0.0

    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.perf_counter()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_sums = {"loss_total": 0.0, "loss_l1": 0.0, "loss_mse": 0.0, "loss_sam_rad": 0.0}
        train_steps = 0
        opt_steps_taken = 0

        for step_idx, batch in enumerate(train_loader):
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred, target = _forward_batch(model, model_type, batch, device)
                loss, parts = criterion(pred, target)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                prev_scale = scaler.get_scale() if use_amp else 1.0
                scaler.step(optimizer)
                scaler.update()
                if (not use_amp) or (scaler.get_scale() >= prev_scale):
                    opt_steps_taken += 1
                optimizer.zero_grad(set_to_none=True)

            for k in train_sums:
                train_sums[k] += parts[k]
            train_steps += 1
            if train_steps % 250 == 0:
                file_logger.info(
                    "Epoch %02d step %d/%d | avg_loss=%.4f | %.1fs",
                    epoch,
                    train_steps,
                    len(train_loader),
                    train_sums["loss_total"] / train_steps,
                    time.perf_counter() - ep_start,
                )
                for h in file_logger.handlers:
                    h.flush()

        if opt_steps_taken > 0:
            scheduler.step()

        model.eval()
        val_sums = {"loss_total": 0.0, "loss_l1": 0.0, "loss_mse": 0.0, "loss_sam_rad": 0.0}
        val_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred, target = _forward_batch(model, model_type, batch, device)
                    _, parts = criterion(pred, target)
                for k in val_sums:
                    val_sums[k] += parts[k]
                val_steps += 1

        train_avgs = {k: v / max(1, train_steps) for k, v in train_sums.items()}
        val_avgs = {k: v / max(1, val_steps) for k, v in val_sums.items()}
        ep_time = time.perf_counter() - ep_start
        ep_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2) if use_cuda else 0.0
        )
        max_vram_mb = max(max_vram_mb, ep_vram_mb)
        current_lr = float(optimizer.param_groups[0]["lr"])

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_avgs["loss_total"],
            "train_l1": train_avgs["loss_l1"],
            "train_mse": train_avgs["loss_mse"],
            "train_sam_rad": train_avgs["loss_sam_rad"],
            "val_loss": val_avgs["loss_total"],
            "val_l1": val_avgs["loss_l1"],
            "val_mse": val_avgs["loss_mse"],
            "val_sam_rad": val_avgs["loss_sam_rad"],
            "epoch_sec": round(ep_time, 2),
            "peak_vram_mb": round(ep_vram_mb, 1),
        }
        history.append(record)
        pd.DataFrame(history).to_csv(exp_dir / "history.csv", index=False)

        improved = val_avgs["loss_total"] < best_val_loss
        if improved:
            best_val_loss = val_avgs["loss_total"]
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        ckpt_payload = {
            "experiment_id": exp_id,
            "model_type": model_type,
            "model_config": cfg["model"],
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "epochs_no_improve": epochs_no_improve,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "history": history,
            "norm_config_path": str(cfg["data"]["norm_config"]),
        }
        torch.save(ckpt_payload, latest_ckpt)
        if improved:
            if best_ckpt.exists():
                shutil.copy2(best_ckpt, ckpt_dir / "previous_best_checkpoint.pt")
            torch.save(ckpt_payload, best_ckpt)

        file_logger.info(
            "Epoch %02d/%02d | train=%.4f | val=%.4f | l1=%.4f | sam=%.4f | lr=%.2e | %.1fs | vram=%.0fMB%s",
            epoch,
            epochs,
            record["train_loss"],
            record["val_loss"],
            record["val_l1"],
            record["val_sam_rad"],
            current_lr,
            ep_time,
            ep_vram_mb,
            " [BEST]" if improved else "",
        )
        for h in file_logger.handlers:
            h.flush()

        if epochs_no_improve >= patience:
            file_logger.info("Early stopping triggered after %d epochs without improvement.", patience)
            break

    total_duration = time.perf_counter() - run_start_time
    meta = {
        "experiment_id": exp_id,
        "config": cfg,
        "num_trainable_params": num_params,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "use_amp": use_amp,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "peak_vram_mb": round(max_vram_mb, 1),
        "run_duration_sec": round(total_duration, 2),
        "best_checkpoint": str(best_ckpt),
        "latest_checkpoint": str(latest_ckpt),
    }
    (exp_dir / "experiment_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    shutil.copy2(config_path, exp_dir / "config.yaml")
    return meta


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Baseline or Multimodal cloud-removal U-Net.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pt.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    meta = run_training(args.config, resume=args.resume)
    print(
        json.dumps(
            {
                k: meta[k]
                for k in (
                    "experiment_id",
                    "best_epoch",
                    "best_val_loss",
                    "peak_vram_mb",
                    "run_duration_sec",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
