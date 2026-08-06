"""Training loop for Mask2Former on MADOS (native combined loss:
classification + mask + Hungarian matching)."""

import argparse

import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.models.build import build_mask2former, build_mask2former_processor


def evaluate(model, dataloader, processor, num_classes, ignore_index, device):
    model.eval()
    intersection = torch.zeros(num_classes)
    union = torch.zeros(num_classes)
    with torch.no_grad():
        for images, masks in dataloader:
            images, masks = images.float().to(device), masks.to(device).long()
            outputs = model(pixel_values=images)
            target_sizes = [masks.shape[-2:]] * images.shape[0]
            preds_list = processor.post_process_semantic_segmentation(
                outputs, target_sizes=target_sizes
            )
            preds = torch.stack(preds_list).to(device).long()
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


def train(model, processor, train_loader, val_loader, cfg, device, save_path):
    epochs = cfg["training"]["epochs"]
    lr = cfg["training"]["mask2former"]["learning_rate"]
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
            images = images.float().to(device)
            images_np = images.cpu().numpy()
            masks_np = masks.cpu().numpy()

            batch_labels = processor.encode_inputs(
                pixel_values_list=[img for img in images_np],
                segmentation_maps=[m for m in masks_np],
                input_data_format="channels_first",
                return_tensors="pt",
            )
            class_labels = [cl.to(device) for cl in batch_labels["class_labels"]]
            mask_labels = [ml.to(device) for ml in batch_labels["mask_labels"]]

            outputs = model(pixel_values=images, class_labels=class_labels, mask_labels=mask_labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["training"]["grad_clip_norm"])
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        val_miou = evaluate(model, val_loader, processor, num_classes, ignore_index, device)
        print(f"Epoch {epoch + 1}/{epochs} — train loss: {epoch_loss / len(train_loader):.4f} — val mIoU: {val_miou:.4f}")

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            torch.save(model.state_dict(), save_path)

    return best_val_miou


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--save-path", default="mask2former_mados_best.pt")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])

    model = build_mask2former(
        cfg["data"]["num_classes"],
        cfg["model"]["mask2former"]["checkpoint"],
        cfg["model"]["mask2former"]["in_channels"],
    ).to(device)
    processor = build_mask2former_processor(cfg["data"]["num_classes"], cfg["data"]["ignore_index"])

    print("Model + processor built. Wire up DataLoaders and call train(...).")
