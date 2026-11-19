"""MiniFASNetV2-SE Presentation Attack Detection Training Script.

Features:
  - Inverted residual depthwise separable architecture with Squeeze-and-Excitation (SE) attention.
  - Training-time Fast Fourier Transform (2D FFT) spectrum auxiliary supervision.
  - Subject-disjoint validation (zero identity leakage).
  - Cross-entropy loss with frequency domain regularization.
  - Evaluates standard ISO/IEC 30107-3 metrics (APCER, BPCER, ACER).
  - Saves best checkpoint for subsequent ONNX export.
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Tuple, List, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from training.model_minifasnet import MiniFASNetV2SE


class MiniFASDataset(Dataset):
    def __init__(self, rows: List[dict], img_size: int = 80, is_train: bool = True):
        self.rows = rows
        self.img_size = img_size
        self.is_train = is_train
        # Standard ImageNet normalization: (x - mean) / std
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        fpath = ROOT_DIR / row["filepath"]
        img = cv2.imread(str(fpath))
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
                img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        # Training data augmentations for generalizable PAD
        if self.is_train:
            # 1. Random horizontal flip
            if np.random.rand() > 0.5:
                img = cv2.flip(img, 1)

            # 2. Random illumination / contrast scaling
            if np.random.rand() > 0.4:
                alpha = np.random.uniform(0.85, 1.15)
                beta = np.random.uniform(-12, 12)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            # 3. Random Gaussian blur (simulates screen resolution and optical defocus)
            if np.random.rand() > 0.7:
                ksize = np.random.choice([3, 5])
                img = cv2.GaussianBlur(img, (ksize, ksize), 0)

            # 4. Random noise injection
            if np.random.rand() > 0.8:
                noise = np.random.normal(0, 4, img.shape).astype(np.float32)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # Normalize to (C, H, W)
        norm_img = ((img.astype(np.float32) / 255.0) - self.mean) / self.std
        tensor = torch.from_numpy(norm_img.transpose(2, 0, 1)).float()
        
        # Label: class 0 = Spoof (Attack), class 1 = Live (Bona Fide)
        bin_label = int(row["binary_label"])
        # In our manifest: 0 was live, 1 was spoof.
        # Let's map target class: 0 -> Spoof (label 1 in manifest), 1 -> Live (label 0 in manifest)
        # Or standard: class 0 = Spoof, class 1 = Live.
        class_target = 1 if bin_label == 0 else 0
        return tensor, torch.tensor(class_target, dtype=torch.long), row.get("attack_subtype", "unknown")


def compute_metrics(y_true: np.ndarray, y_prob_live: np.ndarray, threshold: float = 0.5):
    """
    Computes ISO/IEC 30107-3 presentation attack detection metrics:
      y_true: 1 = Live (Bona Fide), 0 = Spoof (Attack)
      y_prob_live: P(Live)
    """
    # Prediction: 1 = Live, 0 = Spoof
    y_pred_live = (y_prob_live >= threshold).astype(int)
    attack_mask = (y_true == 0)
    bonafide_mask = (y_true == 1)

    # APCER: Attack classified as live (Attack Presentation Classification Error Rate)
    apcer = float(np.mean(y_pred_live[attack_mask] == 1)) if np.any(attack_mask) else 0.0

    # BPCER: Live classified as attack (Bona Fide Presentation Classification Error Rate)
    bpcer = float(np.mean(y_pred_live[bonafide_mask] == 0)) if np.any(bonafide_mask) else 0.0

    # ACER: Average Classification Error Rate
    acer = (apcer + bpcer) / 2.0
    return apcer, bpcer, acer


def train_minifasnet(
    train_csv: Path,
    val_csv: Path,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    save_path: Path = ROOT_DIR / "models" / "best_minifasnet_v2.pt"
):
    with open(train_csv, "r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with open(val_csv, "r", encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))

    print(f"[DATA] Training samples:   {len(train_rows)}")
    print(f"[DATA] Validation samples: {len(val_rows)} (Strict Subject-Disjoint)")

    train_ds = MiniFASDataset(train_rows, img_size=80, is_train=True)
    val_ds = MiniFASDataset(val_rows, img_size=80, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Running training on: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    model = MiniFASNetV2SE(in_channels=3, num_classes=2, export=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acer = 1.0
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            main_logits, fft_logits = model(x)
            loss_main = criterion(main_logits, y)
            loss_fft = criterion(fft_logits, y)
            total_loss = loss_main + 0.4 * loss_fft
            total_loss.backward()
            optimizer.step()
            train_loss += total_loss.item() * len(y)
        train_loss /= len(train_rows)
        scheduler.step()

        # Validation phase
        model.eval()
        val_probs_live, val_trues = [], []
        with torch.no_grad():
            for x, y, _ in val_loader:
                x = x.to(device)
                logits = model(x)  # In eval, returns main_logits
                probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()  # Class 1 = Live
                val_probs_live.extend(probs)
                val_trues.extend(y.numpy())

        val_trues = np.array(val_trues)
        val_probs_live = np.array(val_probs_live)
        apcer, bpcer, acer = compute_metrics(val_trues, val_probs_live, threshold=0.5)

        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {train_loss:.4f} | APCER: {apcer*100:.1f}% | BPCER: {bpcer*100:.1f}% | ACER: {acer*100:.1f}%")

        if acer <= best_acer:
            best_acer = acer
            torch.save({
                "model_state_dict": model.state_dict(),
                "acer": best_acer,
                "epoch": epoch,
                "config": {"img_size": 80, "norm": "standard", "color": "rgb"}
            }, str(save_path))

    print(f"\n[DONE] Best validation ACER: {best_acer*100:.2f}%. Checkpoint saved to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=str, default="data/processed_pad/train.csv")
    parser.add_argument("--val-manifest", type=str, default="data/processed_pad/val.csv")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-path", type=str, default="models/best_minifasnet_v2.pt")
    args = parser.parse_args()

    train_minifasnet(
        train_csv=Path(args.train_manifest),
        val_csv=Path(args.val_manifest),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=Path(args.save_path)
    )


if __name__ == "__main__":
    main()
