"""Confusion matrix and full per-class metrics (Precision, Recall, F1, IoU)
for a trained MADOS segmentation model."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def compute_confusion_matrix_segformer(model, dataloader, num_classes, ignore_index, device):
    model.eval()
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for images, masks in dataloader:
            images, masks = images.float().to(device), masks.to(device).long()
            outputs = model(pixel_values=images)
            preds = torch.argmax(outputs.logits, dim=1)
            preds = F.interpolate(
                preds.unsqueeze(1).float(), size=masks.shape[-2:], mode="nearest"
            ).squeeze(1).long()
            valid = masks != ignore_index
            p, t = preds[valid].cpu().numpy(), masks[valid].cpu().numpy()
            for pc, tc in zip(p, t):
                conf_matrix[tc, pc] += 1
    return conf_matrix


def compute_confusion_matrix_mask2former(model, processor, dataloader, num_classes, ignore_index, device):
    model.eval()
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.no_grad():
        for images, masks in dataloader:
            images, masks = images.float().to(device), masks.to(device).long()
            outputs = model(pixel_values=images)
            target_sizes = [masks.shape[-2:]] * images.shape[0]
            preds_list = processor.post_process_semantic_segmentation(outputs, target_sizes=target_sizes)
            preds = torch.stack(preds_list).to(device).long()
            valid = masks != ignore_index
            p, t = preds[valid].cpu().numpy(), masks[valid].cpu().numpy()
            for pc, tc in zip(p, t):
                conf_matrix[tc, pc] += 1
    return conf_matrix


def compute_full_metrics(conf_matrix, class_names, ignore_index=0, exclude_classes=None):
    """Derives Precision, Recall, F1, IoU per class from a confusion matrix.

    Args:
        exclude_classes: list of class IDs to exclude entirely from the
            returned table and the macro-average (e.g. [14] for Jellyfish,
            if a class has too few samples for a reliable estimate).
    """
    exclude_classes = set(exclude_classes or [])
    num_classes = conf_matrix.shape[0]
    results = []

    for c in range(num_classes):
        if c == ignore_index or c in exclude_classes:
            continue
        tp = conf_matrix[c, c]
        fp = conf_matrix[:, c].sum() - tp
        fn = conf_matrix[c, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        support = conf_matrix[c, :].sum()

        results.append(
            {
                "Class": class_names[c],
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1": round(f1, 4),
                "IoU": round(iou, 4),
                "Support (pixels)": int(support),
            }
        )

    df = pd.DataFrame(results)
    macro_row = {
        "Class": "Macro Average",
        "Precision": round(df["Precision"].mean(), 4),
        "Recall": round(df["Recall"].mean(), 4),
        "F1": round(df["F1"].mean(), 4),
        "IoU": round(df["IoU"].mean(), 4),
        "Support (pixels)": int(df["Support (pixels)"].sum()),
    }
    df = pd.concat([df, pd.DataFrame([macro_row])], ignore_index=True)
    return df
