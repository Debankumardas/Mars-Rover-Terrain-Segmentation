import torch
from torch.utils.data import DataLoader

from dataset import MarsTerrainDataset, VALID_CLASSES


def main():
    print("Building dataset...")

    dataset = MarsTerrainDataset()

    print(f"Dataset length: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    print("Loading first batch...")

    images, masks = next(iter(loader))

    print(f"Image batch shape: {images.shape}")
    print(f"Mask batch shape: {masks.shape}")

    print(f"Image dtype: {images.dtype}")
    print(f"Mask dtype: {masks.dtype}")

    print(
        "Batch mask values:",
        torch.unique(masks).tolist(),
    )

    print(
        "Ignored pixels:",
        (masks == 255).sum().item(),
    )

    assert images.shape == (4, 1, 256, 256)
    assert masks.shape == (4, 256, 256)

    assert images.dtype == torch.float32
    assert masks.dtype == torch.int64

    assert torch.isfinite(images).all()
    assert images.min() >= 0
    assert images.max() <= 1

    assert set(torch.unique(masks).tolist()).issubset(
        VALID_CLASSES
    )

    assert (masks != 255).any()

    print("DataLoader batch test successful!")


if __name__ == "__main__":
    main()