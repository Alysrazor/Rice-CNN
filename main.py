import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from callback import EarlyStopping
from data import make_datasets, split_data, make_loaders
from model import save_model, RiceCNN
from train import validate, train, model_pred
from visualization import save_plots, cm_plot

MODEL_DIR = Path(__file__).resolve().parent / "models"
DATA_PATH = Path(__file__).resolve().parent / "data"
BASMATI_PATH = DATA_PATH / "Basmati"
IPSALA_PATH = DATA_PATH / "Ipsala"
JASMINE_PATH = DATA_PATH / "Jasmine"
KARACADAG_PATH = DATA_PATH / "Karacadag"

TRAIN_PATH = DATA_PATH / "train"
VAL_PATH = DATA_PATH / "val"
TEST_PATH = DATA_PATH / "test"


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_dataset: ImageFolder,
    net: nn.Module,
    early: EarlyStopping,
    dev: torch.device,
    filename: str = "model.pth"
) -> None:
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=1e-3, weight_decay=5e-4, betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5,
        threshold=5e-4
    )
    criterion = nn.CrossEntropyLoss()

    train_loss, val_loss = [], []
    train_acc, val_acc = [], []

    epochs: int = 50

    for epoch in range(epochs):
        print(f"\n[INFO]: Epoch {epoch + 1} of {epochs}")
        train_ep_loss, train_ep_acc = train(
            net, train_loader, optimizer, criterion, dev
        )
        valid_ep_loss, valid_ep_acc = validate(
            net, val_loader, criterion, dev)

        scheduler.step(valid_ep_loss)

        early(valid_ep_loss, net)

        train_loss.append(train_ep_loss)
        val_loss.append(valid_ep_loss)
        train_acc.append(train_ep_acc)
        val_acc.append(valid_ep_acc)

        print(f"\nTraining loss: {train_ep_loss:.4f} | "
              f"Training Accuracy: {train_ep_acc:.2f}%")
        print(f"\nValidation loss: {valid_ep_loss:.4f} | "
              f"Validation Accuracy: {valid_ep_acc:.2f}%")
        print("-" * 50)

        if early.early_stop:
            print("--- Early Stopping. End of training ---")
            break
        time.sleep(1)

    save_model(net, MODEL_DIR / filename)
    model_pred(net, test_dataset, train_loader, dev)
    save_plots(train_acc, val_acc, train_loss, val_loss)


if __name__ == "__main__":
    set_seed()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Path.mkdir(MODEL_DIR, exist_ok=True)

    train_ds, val_ds, test_ds = make_datasets(
        TRAIN_PATH,
        TEST_PATH,
        VAL_PATH,
    )

    train_load, val_load, test_load = make_loaders(
        train_ds, val_ds, test_ds
    )

    model = RiceCNN(num_classes=5).to(device)
    early = EarlyStopping(
        patience=5,
        verbose=True,
        path=str(MODEL_DIR / "best_rice_cnn.pth"),
        restore_best_model=True
    )

    if Path.exists(MODEL_DIR / "best_rice_cnn.pth"):
        print(f"[INFO] Loading model from {MODEL_DIR}/best_rice_cnn.pth")
        model.load_state_dict(torch.load(MODEL_DIR / "best_rice_cnn.pth"))
        cm, labels = model_pred(model, test_ds, test_load, device)
        cm_plot(cm, labels)
    else:
        train_model(
            train_load,
            val_load,
            test_ds,
            model,
            early,
            device,
            "rice_cnn.pth"
        )