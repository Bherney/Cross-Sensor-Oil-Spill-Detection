"""Figure generation: confusion matrix heatmaps, per-class metric bar
charts, and qualitative RGB / ground-truth / prediction comparisons."""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


def plot_confusion_matrix(conf_matrix, class_names, ignore_index=0, title="Confusion Matrix", save_path=None):
    valid_idx = [i for i in range(conf_matrix.shape[0]) if i != ignore_index]
    cm = conf_matrix[np.ix_(valid_idx, valid_idx)]
    labels = [class_names[i] for i in valid_idx]
    cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_norm[i, j]
            if val > 0.05:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        color="white" if val > 0.5 else "black", fontsize=7)
    plt.colorbar(im, label="Recall (row-normalized)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_full_metrics(df, title="Per-Class Metrics", save_path=None):
    df_plot = df[~df["Class"].str.contains("Macro Average")]
    classes = df_plot["Class"].tolist()
    x = np.arange(len(classes))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - 1.5 * width, df_plot["Precision"], width, label="Precision", color="#1f77b4")
    ax.bar(x - 0.5 * width, df_plot["Recall"], width, label="Recall", color="#ff7f0e")
    ax.bar(x + 0.5 * width, df_plot["F1"], width, label="F1", color="#2ca02c")
    ax.bar(x + 1.5 * width, df_plot["IoU"], width, label="IoU", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_grouped_comparison(classes, series: dict, ylabel, title, save_path=None):
    """series: dict mapping model name -> list of values, one per class."""
    x = np.arange(len(classes))
    n = len(series)
    width = 0.8 / n
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(15, 6))
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (n - 1) / 2) * width
        ax.bar(x + offset, values, width, label=name, color=colors[i % len(colors)])

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=n, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def get_class_colormap(num_classes, seed=0):
    np.random.seed(seed)
    colors = np.random.rand(num_classes, 3)
    colors[0] = [0, 0, 0]  # background = black
    return mcolors.ListedColormap(colors)


def denormalize_rgb(image_tensor, mean, std):
    """image_tensor: (C, H, W) normalized tensor -> displayable (H, W, 3) array."""
    img = image_tensor.cpu().numpy().transpose(1, 2, 0)
    rgb = img[:, :, :3] * np.array(std[:3]) + np.array(mean[:3])
    return np.clip(rgb / rgb.max(), 0, 1)
