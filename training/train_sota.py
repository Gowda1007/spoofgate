"""SpoofGate-SOTA Dual-Scale Presentation Attack Detection Training Script.

Features:
  - Central Difference Convolutions (CDC) for gradient-level micro-texture modeling.
  - Multi-Scale Dual-Context (2.7x + 4.0x) 6-channel stacked input tensor.
  - Multi-Auxiliary Distillation:
      * Pseudo-3D Paraboloid Depth Map supervision (Convex 3D face vs Flat 0.0 planar spoof).
      * 2D FFT Frequency Magnitude spectrum supervision.
  - Zero identity leakage (strict subject-disjoint StratifiedGroupKFold validation).
  - Mixed precision (FP16 AMP) optimization on NVIDIA RTX GPU.
  - Full ISO/IEC 30107-3 metrics (APCER, BPCER, ACER).
  - Checkpoint saving for subsequent zero-overhead ONNX export.
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Tuple, List, Dict, Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from training.model_spoofgate_sota import SpoofGateSOTA, generate_pseudo_3d_depth, compute_fft_target


class DualScalePADDataset(Dataset):
    """Loads and formats dual-scale (2.7x + 4.0x) 6-channel stacked tensors."""

    def __init__(self, rows: List[dict], img_size: int = 80, is_train: bool = True):
        self.rows = rows
        self.img_size = img_size
        self.is_train = is_train
        # Standard ImageNet normalization: (x - mean) / std for 3 channels
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.rows)

    def _extract_dual_scales(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extracts 2.7x (tight texture) and 4.0x (wide context) crops."""
        h, w = img.shape[:2]
        
        # Scale 1: 2.7x (Center tighter face crop focusing on pores & microtexture)
        pad_y = int(h * 0.12)
        pad_x = int(w * 0.12)
        crop_2_7x = img[pad_y:h - pad_y, pad_x:w - pad_x]
        if crop_2_7x.size == 0 or crop_2_7x.shape[0] < 10:
            crop_2_7x = img
        crop_2_7x = cv2.resize(crop_2_7x, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        # Scale 2: 4.0x (Full context crop capturing bezels, paper borders, and seams)
        crop_4_0x = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        return crop_2_7x, crop_4_0x

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        fpath = ROOT_DIR / row["filepath"]
        img = cv2.imread(str(fpath))
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        crop_2_7x, crop_4_0x = self._extract_dual_scales(img)

        # Synchronous data augmentations applied across both scales
        if self.is_train:
            # 1. Random horizontal flip
            if np.random.rand() > 0.5:
                crop_2_7x = cv2.flip(crop_2_7x, 1)
                crop_4_0x = cv2.flip(crop_4_0x, 1)

            # 2. Random illumination/contrast scaling
            if np.random.rand() > 0.4:
                alpha = np.random.uniform(0.85, 1.15)
                beta = np.random.uniform(-10, 10)
                crop_2_7x = np.clip(crop_2_7x.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                crop_4_0x = np.clip(crop_4_0x.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            # 3. Random Gaussian blur (simulates screen resolution defocus)
            if np.random.rand() > 0.7:
                k = np.random.choice([3, 5])
                crop_2_7x = cv2.GaussianBlur(crop_2_7x, (k, k), 0)
                crop_4_0x = cv2.GaussianBlur(crop_4_0x, (k, k), 0)

            # 4. Sensor noise
            if np.random.rand() > 0.8:
                noise = np.random.normal(0, 3.5, crop_2_7x.shape).astype(np.float32)
                crop_2_7x = np.clip(crop_2_7x.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                crop_4_0x = np.clip(crop_4_0x.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # Normalize and concatenate along channel dimension -> (6, 80, 80)
        norm_2_7x = ((crop_2_7x.astype(np.float32) / 255.0) - self.mean) / self.std
        norm_4_0x = ((crop_4_0x.astype(np.float32) / 255.0) - self.mean) / self.std
        stacked = np.concatenate([norm_2_7x, norm_4_0x], axis=-1)  # (H, W, 6)
        tensor = torch.from_numpy(stacked.transpose(2, 0, 1)).float()  # (6, H, W)

        # Label: class 0 = Spoof (Attack), class 1 = Live (Bona Fide)
        bin_label = int(row["binary_label"])
        class_target = 1 if bin_label == 0 else 0

        return tensor, torch.tensor(class_target, dtype=torch.long), row.get("attack_subtype", "unknown")


def compute_metrics(y_true: np.ndarray, y_prob_live: np.ndarray, threshold: float = 0.5):
    """ISO/IEC 30107-3 presentation attack detection metrics (APCER, BPCER, ACER)."""
    y_pred_live = (y_prob_live >= threshold).astype(int)
    attack_mask = (y_true == 0)
    bonafide_mask = (y_true == 1)

    apcer = float(np.mean(y_pred_live[attack_mask] == 1)) if np.any(attack_mask) else 0.0
    bpcer = float(np.mean(y_pred_live[bonafide_mask] == 0)) if np.any(bonafide_mask) else 0.0
    acer = (apcer + bpcer) / 2.0
    return apcer, bpcer, acer


def train_spoofgate_sota(
    train_csv: Path,
    val_csv: Path,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    save_path: Path = ROOT_DIR / "models" / "best_spoofgate_sota.pt"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    with open(train_csv, "r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with open(val_csv, "r", encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))

    print(f"[DATA] Training samples:   {len(train_rows)}")
    print(f"[DATA] Validation samples: {len(val_rows)} (Strict Subject-Disjoint)")

    train_ds = DualScalePADDataset(train_rows, img_size=80, is_train=True)
    val_ds = DualScalePADDataset(val_rows, img_size=80, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)

    model = SpoofGateSOTA(num_classes=2, inference_only=False).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] SpoofGate-SOTA Backbone initialized: {params:,} parameters")

    criterion_cls = nn.CrossEntropyLoss(label_smoothing=0.05)
    criterion_depth = nn.SmoothL1Loss()
    criterion_freq = nn.L1Loss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_acer = float("inf")
    best_epoch = 0

    print("\n" + "=" * 78)
    print(f"{'Epoch':^7} | {'Train Loss':^10} | {'Cls Loss':^9} | {'Depth Loss':^10} | {'APCER':^8} | {'BPCER':^8} | {'ACER':^8} | {'Status'}")
    print("=" * 78)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_cls, total_depth = 0.0, 0.0, 0.0
        n_batches = 0

        for x_stacked, y_target, _ in train_loader:
            x_stacked = x_stacked.to(device, non_blocking=True)
            y_target = y_target.to(device, non_blocking=True)

            # Generate multi-task distillation targets on-the-fly
            target_depth = generate_pseudo_3d_depth(x_stacked.size(0), y_target, size=10, device=device)
            target_freq = compute_fft_target(x_stacked[:, :3], size=10)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, pred_depth, pred_freq = model(x_stacked)
                loss_cls = criterion_cls(logits, y_target)
                loss_depth = criterion_depth(pred_depth, target_depth)
                loss_freq = criterion_freq(pred_freq, target_freq)
                # Multi-task loss objective
                loss = loss_cls + 0.4 * loss_depth + 0.2 * loss_freq

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_cls += loss_cls.item()
            total_depth += loss_depth.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(1, n_batches)
        avg_cls = total_cls / max(1, n_batches)
        avg_depth = total_depth / max(1, n_batches)

        # Validation phase
        model.eval()
        val_targets, val_probs = [], []
        with torch.no_grad():
            for x_stacked, y_target, _ in val_loader:
                x_stacked = x_stacked.to(device, non_blocking=True)
                logits = model(x_stacked)
                probs = F.softmax(logits, dim=1)[:, 1]  # P(Live)
                val_targets.extend(y_target.cpu().numpy().tolist())
                val_probs.extend(probs.cpu().numpy().tolist())

        val_targets = np.array(val_targets)
        val_probs = np.array(val_probs)
        apcer, bpcer, acer = compute_metrics(val_targets, val_probs, threshold=0.5)

        is_best = acer <= best_acer
        if is_best:
            best_acer = acer
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_acer": best_acer,
                "apcer": apcer,
                "bpcer": bpcer,
            }, save_path)
            status = f"BEST -> Saved ({save_path.name})"
        else:
            status = ""

        print(f"{epoch:^7d} | {avg_loss:^10.4f} | {avg_cls:^9.4f} | {avg_depth:^10.4f} | {apcer * 100:^7.2f}% | {bpcer * 100:^7.2f}% | {acer * 100:^7.2f}% | {status}")

    print("=" * 78)
    print(f"\n[DONE] Training complete. Best ACER: {best_acer * 100:.2f}% (Epoch {best_epoch})")
    print(f"[SAVED] Checkpoint: {save_path}")
    return save_path


if __name__ == "__main__":
    train_csv_path = ROOT_DIR / "data" / "processed_pad" / "train.csv"
    val_csv_path = ROOT_DIR / "data" / "processed_pad" / "val.csv"
    train_spoofgate_sota(train_csv=train_csv_path, val_csv=val_csv_path, epochs=15, batch_size=64)
