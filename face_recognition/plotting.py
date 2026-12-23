
import matplotlib.pyplot as plt
import numpy as np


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
