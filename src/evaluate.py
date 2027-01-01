from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import MarsTerrainDataset
from model import MarsUNet



CHECKPOINT = Path("checkpoints/best_model_v2.pt")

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
    device = torch.device("cpu")

    dataset = MarsTerrainDataset(split="val")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = MarsUNet(num_classes=NUM_CLASSES)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64,
    )

    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            valid = masks != IGNORE_INDEX

            targets = masks[valid]
            predicted = predictions[valid]

            indices = (
                NUM_CLASSES * targets + predicted
            )

            confusion += torch.bincount(
                indices,
                minlength=NUM_CLASSES ** 2,
            ).reshape(NUM_CLASSES, NUM_CLASSES)

    print("\nCONFUSION MATRIX")
    print("Rows = actual, columns = predicted")
    print(confusion)

    print("\nCLASS DIAGNOSTICS")

    for i, name in enumerate(CLASS_NAMES):
        true_positive = confusion[i, i].item()
        actual = confusion[i, :].sum().item()
        predicted = confusion[:, i].sum().item()

        union = actual + predicted - true_positive

        iou = (
            true_positive / union
            if union > 0
            else float("nan")
        )

        recall = (
            true_positive / actual
            if actual > 0
            else float("nan")
        )

        precision = (
            true_positive / predicted
            if predicted > 0
            else float("nan")
        )

        print(f"\n{name}")
        print(f"  Actual pixels:    {actual:,}")
        print(f"  Predicted pixels: {predicted:,}")
        print(f"  Correct pixels:   {true_positive:,}")
        print(f"  Precision:        {precision:.4f}")
        print(f"  Recall:           {recall:.4f}")
        print(f"  IoU:              {iou:.4f}")

    print("\nCheckpoint epoch:", checkpoint["epoch"])
    print("Checkpoint mIoU:", checkpoint["val_miou"])


if __name__ == "__main__":
    main()