from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

matplotlib.use('Agg')

PLOT_DIR = Path(__file__).resolve().parent / "plots"


def save_plots(
    train_acc: list,
    val_acc: list,
    train_loss: list,
    val_loss: list,
) -> None:
    Path.mkdir(PLOT_DIR, exist_ok=True)

    plt.figure(figsize=(10, 10))
    plt.plot(
        train_acc,
        color="blue",
        linestyle="-",
        label="Train Accuracy",
    )
    plt.plot(
        val_acc,
        color="green",
        linestyle="-",
        label="Validation Accuracy",
    )

    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(PLOT_DIR / "Accuracy.png")

    plt.figure(figsize=(10, 10))
    plt.plot(
        train_loss,
        color="blue",
        linestyle="-",
        label="Train Loss",
    )
    plt.plot(
        val_loss,
        color="green",
        linestyle="-",
        label="Validation Loss",
    )

    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(PLOT_DIR / "Loss.png")

def cm_plot(
    confusion_matrix: np.ndarray | None = None,
    labels: list | None = None
) -> None:
    if confusion_matrix is not None:
        cm_img = ConfusionMatrixDisplay(
            confusion_matrix, display_labels=labels)

        fig, ax = plt.subplots(figsize=(10, 10))
        cm_img.plot(ax=ax, cmap="Blues", colorbar=True)

        plt.savefig(PLOT_DIR / "ConfusionMatrix.png")