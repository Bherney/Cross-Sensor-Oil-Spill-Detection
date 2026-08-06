"""Training loop for SegFormer-B2 on MADOS (unweighted cross-entropy)."""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.models.build import build_segformer


def evaluate(model, dataloader, num_classes, ignore_index, device):
    model.eval()
    intersection = torch.zeros(num_classes)
    union = torch.zeros(num_classes)
    with torch.no_grad():
        for images, masks in dataloader:
            images, masks = images.float().to(device), masks.to(device).long()
            outputs = model(pixel_values=images)
            preds = torch.argmax(outputs.logits, dim=1)
            preds = F.interpolate(
                preds.unsqueeze(1).float(), size=masks.shape[-2:], mode="nearest"
            ).squeeze(1).long()
            valid = masks != ignore_index
            for c in range(num_classes):
                if c == ignore_index:
                    continue
                pred_c, mask_c = (preds == c) & valid, (masks == c) & valid
                intersection[c] += (pred_c & mask_c).sum().item()
                union[c] += (pred_c | mask_c).sum().item()

    valid_classes = [c for c in range(num_classes) if c != ignore_index]
    iou = intersection / (union + 1e-8)
    return iou[valid_classes].mean().item()


def train(model, train_loader, val_loader, cfg, device, save_path):
    epochs = cfg["training"]["epochs"]
    lr = cfg["training"]["segformer"]["learning_rate"]
    num_classes = cfg["data"]["num_classes"]
    ignore_index = cfg["data"]["ignore_index"]

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=cfg["training"]["weight_decay"])
    total_steps = epochs * len(train_loader)
    warmup_steps = int(cfg["training"]["warmup_ratio"] * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = LambdaLR(optimizer, lr_lambda)
    best_val_miou = 0.0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.float().to(device), masks.to(device).long()
            outputs = model(pixel_values=images, labels=masks)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["training"]["grad_clip_norm"])
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        val_miou = evaluate(model, val_loader, num_classes, ignore_index, device)
        print(f"Epoch {epoch + 1}/{epochs} — train loss: {epoch_loss / len(train_loader):.4f} — val mIoU: {val_miou:.4f}")

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            torch.save(model.state_dict(), save_path)

    return best_val_miou


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--save-path", default="segformer_mados_best.pt")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])

    model = build_segformer(
        cfg["data"]["num_classes"],
        cfg["model"]["segformer"]["checkpoint"],
        cfg["model"]["segformer"]["in_channels"],
    ).to(device)

    # NOTE: build train_loader / val_loader using src.data.dataset before calling train()
    print("Model built. Wire up DataLoaders and call train(model, train_loader, val_loader, cfg, device, args.save_path).")
