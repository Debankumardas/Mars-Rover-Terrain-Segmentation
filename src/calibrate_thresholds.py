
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

# Big-rock probability thresholds to test.
THRESHOLDS = [
    round(x / 100, 2)
    for x in range(70, 83)
]


def update_confusion(confusion, predictions, targets):
    valid = targets != IGNORE_INDEX

    targets = targets[valid]
    predictions = predictions[valid]

    indices = NUM_CLASSES * targets + predictions

    confusion += torch.bincount(
        indices,
        minlength=NUM_CLASSES ** 2,
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def calculate_metrics(confusion):
    class_ious = []

    for i in range(NUM_CLASSES):
        tp = confusion[i, i].item()
        actual = confusion[i, :].sum().item()
        predicted = confusion[:, i].sum().item()

        union = actual + predicted - tp

        iou = tp / union if union > 0 else float("nan")
        class_ious.append(iou)

    valid_ious = [
        value for value in class_ious
        if not torch.isnan(torch.tensor(value))
    ]

    miou = sum(valid_ious) / len(valid_ious)

    return class_ious, miou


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

    # One confusion matrix for ordinary argmax
    baseline_confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64,
    )

    # One confusion matrix per threshold
    threshold_confusions = {
        threshold: torch.zeros(
            NUM_CLASSES,
            NUM_CLASSES,
            dtype=torch.int64,
        )
        for threshold in THRESHOLDS
    }

    print("Running validation inference...")

    with torch.inference_mode():
        for batch_index, (images, masks) in enumerate(loader):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)

            # Standard argmax baseline
            baseline_predictions = outputs.argmax(dim=1)

            update_confusion(
                baseline_confusion,
                baseline_predictions,
                masks,
            )

            # Best non-big-rock class for each pixel
            non_rock_predictions = (
                probabilities[:, :3, :, :].argmax(dim=1)
            )

            big_rock_probability = probabilities[:, 3, :, :]

            for threshold in THRESHOLDS:
                predictions = torch.where(
                    big_rock_probability >= threshold,
                    torch.full_like(non_rock_predictions, 3),
                    non_rock_predictions,
                )

                update_confusion(
                    threshold_confusions[threshold],
                    predictions,
                    masks,
                )

            if (batch_index + 1) % 10 == 0:
                print(
                    f"Processed {batch_index + 1}/{len(loader)} batches"
                )

    # Baseline results
    baseline_ious, baseline_miou = calculate_metrics(
        baseline_confusion
    )

    print("\nBASELINE: STANDARD ARGMAX")
    print(f"mIoU: {baseline_miou:.4f}")

    for name, iou in zip(CLASS_NAMES, baseline_ious):
        print(f"{name:12s}: {iou:.4f}")

    # Threshold results
    results = []

    print("\nTHRESHOLD CALIBRATION RESULTS")
    print(
        f"{'Threshold':>10} "
        f"{'BigRock IoU':>12} "
        f"{'Precision':>10} "
        f"{'Recall':>10} "
        f"{'mIoU':>10} "
        f"{'Predicted':>12}"
    )

    for threshold in THRESHOLDS:
        confusion = threshold_confusions[threshold]

        ious, miou = calculate_metrics(confusion)

        tp = confusion[3, 3].item()
        actual = confusion[3, :].sum().item()
        predicted = confusion[:, 3].sum().item()

        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0

        results.append({
            "threshold": threshold,
            "bigrock_iou": ious[3],
            "precision": precision,
            "recall": recall,
            "miou": miou,
            "predicted": predicted,
            "ious": ious,
        })

        print(
            f"{threshold:10.2f} "
            f"{ious[3]:12.4f} "
            f"{precision:10.4f} "
            f"{recall:10.4f} "
            f"{miou:10.4f} "
            f"{predicted:12,}"
        )

    # Best big-rock IoU
    best_rock = max(
        results,
        key=lambda result: result["bigrock_iou"],
    )

    # Best overall mIoU
    best_overall = max(
        results,
        key=lambda result: result["miou"],
    )

    print("\nBEST BIG-ROCK IoU")
    print(f"Threshold: {best_rock['threshold']:.2f}")
    print(f"Big-rock IoU: {best_rock['bigrock_iou']:.4f}")
    print(f"mIoU: {best_rock['miou']:.4f}")

    print("\nBEST OVERALL mIoU")
    print(f"Threshold: {best_overall['threshold']:.2f}")
    print(f"mIoU: {best_overall['miou']:.4f}")
    print(f"Big-rock IoU: {best_overall['bigrock_iou']:.4f}")

    print("\nCheckpoint epoch:", checkpoint["epoch"])


if __name__ == "__main__":
    main()