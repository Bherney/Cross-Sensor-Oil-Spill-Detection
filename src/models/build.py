"""Construct SegFormer-B2 and Mask2Former with channel-adapted patch
embeddings for 4-channel (RGB+NIR) Sentinel-2 input.

Adaptation strategy: pretrained RGB filter weights are copied directly;
the additional NIR channel is initialised as the mean of the three
pretrained RGB channel weights (weight inflation), preserving pretrained
representational quality rather than randomly reinitialising the stem.
"""

import torch
import torch.nn as nn
from transformers import (
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
    SegformerForSemanticSegmentation,
)


def _inflate_conv(old_proj: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    new_proj = nn.Conv2d(
        in_channels,
        old_proj.out_channels,
        kernel_size=old_proj.kernel_size,
        stride=old_proj.stride,
        padding=old_proj.padding,
        bias=(old_proj.bias is not None),
    )
    with torch.no_grad():
        new_proj.weight[:, :3] = old_proj.weight.clone()
        new_proj.weight[:, 3:in_channels] = old_proj.weight.mean(dim=1, keepdim=True)
        if old_proj.bias is not None:
            new_proj.bias = nn.Parameter(old_proj.bias.clone())
    return new_proj


def build_segformer(
    num_classes: int, checkpoint: str = "nvidia/mit-b2", in_channels: int = 4
) -> SegformerForSemanticSegmentation:
    model = SegformerForSemanticSegmentation.from_pretrained(
        checkpoint, num_labels=num_classes, ignore_mismatched_sizes=True
    )
    old_proj = model.segformer.encoder.patch_embeddings[0].proj
    model.segformer.encoder.patch_embeddings[0].proj = _inflate_conv(old_proj, in_channels)
    return model


def build_mask2former(
    num_classes: int,
    checkpoint: str = "facebook/mask2former-swin-base-IN21k-ade-semantic",
    in_channels: int = 4,
) -> Mask2FormerForUniversalSegmentation:
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        checkpoint, num_labels=num_classes, ignore_mismatched_sizes=True
    )
    old_proj = model.model.pixel_level_module.encoder.embeddings.patch_embeddings.projection
    model.model.pixel_level_module.encoder.embeddings.patch_embeddings.projection = (
        _inflate_conv(old_proj, in_channels)
    )
    return model


def build_mask2former_processor(num_classes: int, ignore_index: int) -> Mask2FormerImageProcessor:
    return Mask2FormerImageProcessor(
        do_resize=False,
        do_rescale=False,
        do_normalize=False,
        ignore_index=ignore_index,
        num_labels=num_classes,
    )
