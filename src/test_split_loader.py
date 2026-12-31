import csv
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import (
    MarsTerrainDataset,
    SPLIT_PATH,
    VALID_CLASSES,
)


def main():
    print("=" * 50)
    print("SPLIT DATASET INTEGRATION TEST")
    print("=" * 50)

    train_dataset = MarsTerrainDataset(
        split="train"
    )

    val_dataset = MarsTerrainDataset(
        split="val"
    )

    train_indices = set(
        train_dataset.row_indices
    )

    val_indices = set(
        val_dataset.row_indices
    )

    with Path(SPLIT_PATH).open(
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    csv_train = {
        int(r["row_index"])
        for r in records
        if r["split"] == "train"
    }

    csv_val = {
        int(r["row_index"])
        for r in records
        if r["split"] == "val"
    }

    # Exact membership checks.
    assert len(train_dataset) == 818
    assert len(val_dataset) == 204

    assert train_indices == csv_train
    assert val_indices == csv_val

    assert train_indices.isdisjoint(val_indices)

    assert len(train_indices | val_indices) == 1022

    print("\n--- Dataset membership ---")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(
        f"Row overlap: "
        f"{len(train_indices & val_indices)}"
    )
    print("Exact CSV membership: PASSED")

    # Test representative samples from beginning,
    # middle and end of each partition.
    for name, dataset in [
        ("Train", train_dataset),
        ("Validation", val_dataset),
    ]:
        positions = [
            0,
            len(dataset) // 2,
            len(dataset) - 1,
        ]

        for position in positions:
            image, mask = dataset[position]

            assert image.shape == (1, 256, 256)
            assert mask.shape == (256, 256)

            assert image.dtype == torch.float32
            assert mask.dtype == torch.int64

            assert image.min() >= 0
            assert image.max() <= 1

            assert set(
                torch.unique(mask).tolist()
            ).issubset(VALID_CLASSES)

        print(f"{name} sample checks: PASSED")

    # First DataLoader batch from each split.
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    for name, loader in [
        ("Train", train_loader),
        ("Validation", val_loader),
    ]:
        images, masks = next(iter(loader))

        assert images.shape == (4, 1, 256, 256)
        assert masks.shape == (4, 256, 256)

        print(
            f"{name} batch: "
            f"{tuple(images.shape)}, "
            f"{tuple(masks.shape)}"
        )

    print("\nIntegration test successful!")


if __name__ == "__main__":
    main()