import torch
from torch.utils.data import DataLoader

from dataset import MarsTerrainDataset


NUM_CLASSES = 4
IGNORE_INDEX = 255
BATCH_SIZE = 4

CLASS_NAMES = [
    "Soil",
    "Bedrock",
    "Sand",
    "Big rock",
]


def main():
    dataset = MarsTerrainDataset(split="train")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    counts = torch.zeros(
        NUM_CLASSES,
        dtype=torch.int64,
    )

    for batch_index, (_, masks) in enumerate(
        loader,
        start=1,
    ):
        valid_masks = masks[
            masks != IGNORE_INDEX
        ]

        counts += torch.bincount(
            valid_masks,
            minlength=NUM_CLASSES,
        )

        if batch_index % 50 == 0:
            print(
                f"Processed {batch_index}/{len(loader)} batches"
            )

    total = counts.sum().item()

    print("\nTRAINING CLASS DISTRIBUTION")
    print("=" * 45)

    for i, name in enumerate(CLASS_NAMES):
        count = counts[i].item()
        percentage = 100 * count / total

        print(
            f"{name:12s}: "
            f"{count:12,} pixels "
            f"({percentage:.3f}%)"
        )

    print("=" * 45)
    print("Total valid pixels:", f"{total:,}")


if __name__ == "__main__":
    main()