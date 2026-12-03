"""Train a small custom CNN to regress person bounding boxes from COCO images."""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dataset import CocoPoseDataset

ROOT = Path(__file__).resolve().parent


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PoseBoxCNN(nn.Module):
    """Custom CNN, trained from scratch; outputs normalized cx, cy, width, height."""
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 192),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.regression_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.regression_head(self.features(x))


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, width, height = boxes.unbind(dim=1)
    return torch.stack((cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2), dim=1)


def custom_box_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 regression + (1 - IoU) penalty for geometric consistency."""
    regression = nn.functional.smooth_l1_loss(predictions, targets)
    pred_xyxy = cxcywh_to_xyxy(predictions)
    target_xyxy = cxcywh_to_xyxy(targets)
    top_left = torch.maximum(pred_xyxy[:, :2], target_xyxy[:, :2])
    bottom_right = torch.minimum(pred_xyxy[:, 2:], target_xyxy[:, 2:])
    intersection_wh = (bottom_right - top_left).clamp(min=0)
    intersection = intersection_wh[:, 0] * intersection_wh[:, 1]
    pred_area = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=0) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=0)
    target_area = (target_xyxy[:, 2] - target_xyxy[:, 0]).clamp(min=0) * (target_xyxy[:, 3] - target_xyxy[:, 1]).clamp(min=0)
    union = pred_area + target_area - intersection + 1e-6
    iou_loss = 1.0 - (intersection / union).mean()
    return regression + iou_loss


def run_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer | None, device: torch.device) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_items = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(images)
            loss = custom_box_loss(predictions, targets)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.item()) * images.size(0)
        total_items += images.size(0)
    return total_loss / max(total_items, 1)


def train(args: argparse.Namespace) -> None:
    from torch.utils.tensorboard import SummaryWriter
    coco_path = ROOT / "dataset" / "annotations" / "instances_default.json"
    image_root = ROOT / "dataset" / "images"
    train_dataset = CocoPoseDataset(coco_path, image_root, image_size=args.image_size, augment=True)
    val_dataset = CocoPoseDataset(coco_path, image_root, image_size=args.image_size, augment=False)
    if len(train_dataset) < 2:
        raise ValueError("Need at least 2 annotated images for a train/validation split.")

    indices = list(range(len(train_dataset)))
    random.Random(args.seed).shuffle(indices)
    val_count = max(1, int(round(len(indices) * args.val_fraction)))
    if val_count >= len(indices):
        val_count = 1
    train_indices, val_indices = indices[val_count:], indices[:val_count]
    train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}; samples: train={len(train_indices)}, validation={len(val_indices)}")
    model = PoseBoxCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    output_dir = ROOT / "outputs"
    model_dir = ROOT / "models"
    log_dir = ROOT / "logs" / "tensorboard"
    output_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "training_metrics.csv"
    writer = SummaryWriter(log_dir=str(log_dir))
    best_val = float("inf")
    patience_count = 0

    try:
        with metrics_path.open("w", newline="", encoding="utf-8") as file:
            csv_writer = csv.writer(file)
            csv_writer.writerow(["epoch", "train_loss", "val_loss", "learning_rate"])
            for epoch in range(1, args.epochs + 1):
                train_loss = run_epoch(model, train_loader, optimizer, device)
                val_loss = run_epoch(model, val_loader, None, device)
                scheduler.step(val_loss)
                current_lr = optimizer.param_groups[0]["lr"]
                csv_writer.writerow([epoch, train_loss, val_loss, current_lr])
                file.flush()
                writer.add_scalar("loss/train", train_loss, epoch)
                writer.add_scalar("loss/validation", val_loss, epoch)
                writer.add_scalar("learning_rate", current_lr, epoch)
                sample_images, _ = next(iter(train_loader))
                writer.add_images("augmented_training_samples", sample_images[:4], epoch)
                print(f"Epoch {epoch:03d}/{args.epochs} | train={train_loss:.4f} | val={val_loss:.4f} | lr={current_lr:.2e}")
                if val_loss < best_val:
                    best_val = val_loss
                    patience_count = 0
                    torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, model_dir / "pose_box_cnn_best.pth")
                else:
                    patience_count += 1
                    if patience_count >= args.early_stopping_patience:
                        print("Early stopping: validation loss did not improve.")
                        break
    finally:
        writer.close()
    print(f"Best validation loss: {best_val:.4f}")
    print(f"Metrics: {metrics_path}")
    print(f"TensorBoard logs: {log_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
