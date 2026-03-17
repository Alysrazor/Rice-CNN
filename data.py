import math
import os
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2


def split_data(
    source_dir: Path,
    train_dir: Path,
    test_dir: Path,
    val_dir: Path,
    train_size: float = 0.6,
    val_size: float = 0.2,
    extension: str = "*.jpg"
) -> None:
    src = Path(source_dir)

    train = Path(train_dir)
    train.mkdir(parents=True, exist_ok=True)

    test = Path(test_dir)
    test.mkdir(parents=True, exist_ok=True)

    val = Path(val_dir)
    val.mkdir(parents=True, exist_ok=True)

    all_files = sorted(list(src.glob(extension)))
    total_files = len(all_files)

    num_train = math.ceil(total_files * train_size)
    num_val = math.ceil(total_files * val_size)

    train_files = all_files[:num_train]
    val_files = all_files[num_train:num_train + num_val]
    test_files = all_files[num_train + num_val:]

    moved_train = move_files(src, train, train_files, extension)
    moved_val = move_files(src, val, val_files, extension)
    moved_test = move_files(src, test, test_files, extension)

    print(f"Moved {moved_train} train files\n"
          f"Moved {moved_val} val files\n"
          f"Moved {moved_test} test files")


def move_files(
    source_dir: Path,
    dest_dir: Path,
    files: list[Path],
    extension: str = "*.jpg"
) -> int:
    src = Path(source_dir)
    dest = Path(dest_dir)

    try:
        if not os.path.isdir(src):
            raise FileNotFoundError(f"{src} does not exist.")

        if not os.path.isdir(dest):
            raise FileNotFoundError(f"{dest} does not exist.")

        moved_files = 0
        for filename in files:
            file_path = os.path.join(src, filename)

            if not os.path.isfile(file_path):
                continue

            if extension and not filename.suffix.lower() == extension.replace('*', ''):
                continue

            dest_path = os.path.join(dest, filename.name)
            shutil.move(file_path, dest_path)

            moved_files += 1

        return moved_files
    except IOError as e:
        print(f"Error: {e}")
        return 0


def make_datasets(
    train_dir: Path,
    test_dir: Path,
    val_dir: Path,
) -> tuple[ImageFolder, ImageFolder, ImageFolder] | None:
    transform = v2.Compose([
        v2.ToImage(),

        v2.RandomRotation(degrees=180),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.RandomResizedCrop(size=(250, 250), scale=(0.8, 1.0)),

        v2.ColorJitter(brightness=0.2, contrast=0.2),

        v2.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),

        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    try:
        train_ds = ImageFolder(train_dir, transform=transform)
        val_ds = ImageFolder(val_dir, transform=transform)
        test_ds = ImageFolder(test_dir, transform=transform)

        return train_ds, val_ds, test_ds
    except IOError as e:
        print(f"Error: {e}")


def make_loaders(
    train_ds: ImageFolder,
    val_ds: ImageFolder,
    test_ds: ImageFolder,
    batch_size: int = 32
) -> tuple[DataLoader, DataLoader, DataLoader] | None:
    train_loader = DataLoader(
        dataset=train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        dataset=val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    test_loader = DataLoader(
        dataset=test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    return train_loader, val_loader, test_loader