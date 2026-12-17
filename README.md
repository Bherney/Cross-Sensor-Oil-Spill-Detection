# Cross-Sensor Oil Spill Detection on MADOS (Sentinel-2)

Transformer-based semantic segmentation (SegFormer-B2, Mask2Former) for marine
pollutant and sea-surface feature detection on the MADOS Sentinel-2 benchmark,
extending the LADOS aerial-imagery baseline (Ohaga et al.) to satellite
multispectral imagery, and benchmarking against the published MariNeXt
baseline (Kikaki et al., 2024). This research was co-authored with Williams Adaji

## Overview

- **Dataset:** [MADOS](https://zenodo.org/records/10664073) — 174 Sentinel-2
  scenes, 2,803 patches, 15 thematic classes (Marine Debris, Oil Spill,
  Sargassum, water-related classes, etc.)
- **Input:** 4-channel (RGB + NIR) Sentinel-2 imagery at native 10 m
  resolution, channel-adapted from pretrained 3-channel checkpoints
- **Models:** SegFormer-B2 (`nvidia/mit-b2`), Mask2Former
  (`facebook/mask2former-swin-base-IN21k-ade-semantic`)
- **Baseline:** MariNeXt (Kikaki et al., 2024), mIoU 0.643 / macro-F1 0.760
  on the full 15-class benchmark

## Repository structure

```
mados-segmentation/
├── src/
│   ├── data/            # Download, dataset class, band/class constants
│   ├── models/          # Model construction + channel adaptation
│   ├── training/         # Training loops for each architecture
│   ├── evaluation/       # Confusion matrix, per-class metrics
│   └── visualization/    # Bar charts, confusion matrix plots, qualitative maps
├── notebooks/             # Original Kaggle training notebooks
├── results/
│   ├── metrics/           # Saved CSVs of per-class results
│   └── figures/           # Saved PNGs
├── configs/
│   └── config.yaml        # All hyperparameters in one place
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**1. Download and prepare data**
```bash
python -m src.data.download
```

**2. Train a model**
```bash
python -m src.training.train_segformer --config configs/config.yaml
python -m src.training.train_mask2former --config configs/config.yaml
```

**3. Evaluate and generate results**
```bash
python -m src.evaluation.metrics --model segformer --checkpoint <path>
python -m src.evaluation.metrics --model mask2former --checkpoint <path>
```

**4. Generate figures**
```bash
python -m src.visualization.plots
```

## Results

| Model | mIoU | Macro-F1 |
|---|---|---|
| MariNeXt (baseline) | 0.643 | 0.760 |
| SegFormer-B2 (ours) | 0.726 | 0.807 |
| Mask2Former (ours) | 0.604 | 0.699 |

Full per-class results are in `results/metrics/`.

## Reproducibility

- Framework: PyTorch 2.10 (CUDA 12.8), HuggingFace Transformers
- Hardware: NVIDIA Tesla T4 GPU (Kaggle)
- Random seed: 42 (NumPy, PyTorch, Python `random`)
- 40 epochs, batch size 8, AdamW, linear warmup + decay

See `configs/config.yaml` for the complete configuration.

## Citation

If you use this code, please cite the original benchmark datasets and
architectures:

- Kikaki et al. (2024). *Detecting Marine pollutants and Sea Surface
  features with Deep learning in Sentinel-2 imagery.* ISPRS Journal of
  Photogrammetry and Remote Sensing.
- Xie et al. (2021). *SegFormer: Simple and Efficient Design for
  Semantic Segmentation with Transformers.*
- Cheng et al. (2022). *Masked-attention Mask Transformer for
  Universal Image Segmentation.*

## License

MIT (or update to match your institution's policy)
