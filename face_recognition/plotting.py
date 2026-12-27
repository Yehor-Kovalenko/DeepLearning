import math

import matplotlib.pyplot as plt
import numpy as np
import umap
from PIL import Image

from face_recognition.experiments import extract_representations_for_layer


def plot_metrics(
    metrics: dict[str, list[float]],
    labels: list[str] | None = None,
    title: str = "Model Metrics",
    ylabel: str = "Value",
    save_path: str = "metrics.png",
    num_ticks: int = 10
):
    if not metrics:
        raise ValueError("At least one metric is required.")

    num_epochs = len(next(iter(metrics.values())))

    if num_epochs == 0:
        raise ValueError("Metrics cannot be empty.")

    for name, values in metrics.items():
        if len(values) != num_epochs:
            raise ValueError(
                f"Metric '{name}' has an incorrect number of values."
            )

    if labels is None:
        labels = list(range(1, num_epochs + 1))

    if len(labels) != num_epochs:
        raise ValueError("Number of labels must match metric lengths.")

    x = np.arange(1, num_epochs + 1)

    plt.figure(figsize=(10, 5))

    for name, values in metrics.items():
        plt.plot(
            x,
            values,
            marker="o",
            markersize=3,
            linewidth=2,
            label=name
        )

    # Select a limited number of X-axis ticks,
    # always including the first and last epoch.
    tick_positions = np.unique(
        np.linspace(0, num_epochs - 1, min(num_ticks, num_epochs), dtype=int)
    )

    plt.xticks(
        x[tick_positions],
        [labels[i] for i in tick_positions]
    )

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_umap(model, loader, layer="feature_extraction", save_path="plotting/umap.png"):
    features, labels = extract_representations_for_layer(model, loader, layer)

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    embedding = reducer.fit_transform(features)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    attributes = [
        ("Male", ["Female", "Male"]),
        ("Smiling", ["Not smiling", "Smiling"]),
    ]

    # same points in both plots, colored by a different attribute
    for i, (ax, (title, names)) in enumerate(zip(axes, attributes)):
        for value, name in enumerate(names):
            mask = labels[:, i] == value
            ax.scatter(embedding[mask, 0], embedding[mask, 1], s=8, alpha=0.6, label=name)
        ax.set_title(title)
        ax.legend()

    fig.suptitle(f"UMAP of {layer} features")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def combine_plots(paths, save_path, cols=3):
    images = [Image.open(p).convert("RGB") for p in paths]
    cell_w = max(img.width for img in images)
    cell_h = max(img.height for img in images)
    n_rows = math.ceil(len(images) / cols)

    canvas = Image.new("RGB", (cols * cell_w, n_rows * cell_h), "white")
    for i, img in enumerate(images):
        canvas.paste(img, ((i % cols) * cell_w, (i // cols) * cell_h))
    canvas.save(save_path)