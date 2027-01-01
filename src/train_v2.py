import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import MarsTerrainDataset
from model import MarsUNet


SEED = 42
NUM_CLASSES = 4
IGNORE_INDEX = 255

BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "best_model_v2.pt"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def update_confusion_matrix(
    confusion_matrix,
    predictions,
    targets,
):
    valid = targets != IGNORE_INDEX

    targets = targets[valid]
    predictions = predictions[valid]

    if targets.numel() == 0:
        return

    indices = (
        NUM_CLASSES * targets + predictions
    )

    counts = torch.bincount(
        indices,
        minlength=NUM_CLASSES ** 2,
    )

    confusion_matrix += counts.reshape(
        NUM_CLASSES,
        NUM_CLASSES,
    )


def calculate_metrics(confusion_matrix):
    matrix = confusion_matrix.double()

    true_positive = matrix.diag()

    actual = matrix.sum(dim=1)
    predicted = matrix.sum(dim=0)

    union = actual + predicted - true_positive

    iou = torch.full(
        (NUM_CLASSES,),
        float("nan"),
        dtype=torch.float64,
    )

    valid_classes = union > 0

    iou[valid_classes] = (
        true_positive[valid_classes]
        / union[valid_classes]
    )

    mean_iou = iou[valid_classes].mean().item()

    total = matrix.sum().item()

    pixel_accuracy = (
        true_positive.sum().item() / total
        if total > 0
        else float("nan")
    )

    return iou.tolist(), mean_iou, pixel_accuracy


def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
):
    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_weight = 0.0

    confusion_matrix = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.int64,
    )

    context = (
        torch.enable_grad()
        if training
        else torch.inference_mode()
    )

    with context:
        for batch_index, (images, masks) in enumerate(
            loader,
            start=1,
        ):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            valid_pixels = (
                masks != IGNORE_INDEX
            ).sum().item()

            if valid_pixels == 0:
                continue

            if training:
                optimizer.zero_grad(
                    set_to_none=True
                )

            outputs = model(images)

            loss_sum = criterion(outputs, masks)

            batch_weight = criterion.weight[
                masks[masks != IGNORE_INDEX]
            ].sum()

            loss = loss_sum / batch_weight

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss detected"
                )

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss_sum.item()
            total_weight += batch_weight.item()

            predictions = outputs.argmax(dim=1)

            update_confusion_matrix(
                confusion_matrix,
                predictions,
                masks,
            )

            if batch_index % 25 == 0:
                print(
                    f"  Batch {batch_index}/"
                    f"{len(loader)}",
                    flush=True,
                )

    if total_weight == 0:
        raise RuntimeError(
            "No valid pixels processed"
        )

    average_loss = (
        total_loss / total_weight
    )

    iou, mean_iou, pixel_accuracy = (
        calculate_metrics(confusion_matrix)
    )

    return (
        average_loss,
        iou,
        mean_iou,
        pixel_accuracy,
    )


def main():
    set_seed(SEED)

    print("=" * 55)
    print("MARS TERRAIN SEGMENTATION TRAINING")
    print("=" * 55)

    print(f"Device: {DEVICE}")
    print(f"Seed: {SEED}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")

    print("\nLoading training dataset...")
    train_dataset = MarsTerrainDataset(
        split="train"
    )

    print("Loading validation dataset...")
    val_dataset = MarsTerrainDataset(
        split="val"
    )

    assert len(train_dataset) == 818
    assert len(val_dataset) == 204

    assert not (
        set(train_dataset.row_indices)
        & set(val_dataset.row_indices)
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = MarsUNet(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    class_counts = torch.tensor(
        [
            10289747,
            15240802,
            4153510,
            258842,
        ],
        dtype=torch.float32,
    )

    class_frequencies = (
        class_counts / class_counts.sum()
    )

    class_weights = torch.rsqrt(class_frequencies)

    class_weights = (
        class_weights / class_weights.mean()
    ).to(DEVICE)

    print("\nClass weights:")

    for name, weight in zip(
        ["Soil", "Bedrock", "Sand", "Big rock"],
        class_weights.tolist(),
    ):
        print(f"  {name}: {weight:.4f}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_val_miou = float("-inf")
    best_epoch = None

    class_names = [
        "Soil",
        "Bedrock",
        "Sand",
        "Big rock",
    ]

    for epoch in range(1, EPOCHS + 1):
        start_time = time.perf_counter()

        print(
            f"\nEpoch {epoch}/{EPOCHS}",
            flush=True,
        )

        train_loss, _, train_miou, _ = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        (
            val_loss,
            val_iou,
            val_miou,
            val_accuracy,
        ) = run_epoch(
            model,
            val_loader,
            criterion,
        )

        elapsed = time.perf_counter() - start_time

        print(f"Training loss:   {train_loss:.6f}")
        print(f"Validation loss: {val_loss:.6f}")
        print(f"Training mIoU:   {train_miou:.4f}")
        print(f"Validation mIoU: {val_miou:.4f}")
        print(f"Pixel accuracy:  {val_accuracy:.4f}")

        print("Validation class IoU:")

        for name, score in zip(
            class_names,
            val_iou,
        ):
            print(f"  {name}: {score:.4f}")

        print(f"Epoch time: {elapsed:.1f} seconds")

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "optimizer_state_dict":
                        optimizer.state_dict(),
                    "val_miou": val_miou,
                    "val_iou": val_iou,
                    "val_loss": val_loss,
                    "seed": SEED,
                    "num_classes": NUM_CLASSES,
                },
                CHECKPOINT_PATH,
            )

            print(
                f"Saved best checkpoint: "
                f"{CHECKPOINT_PATH}"
            )

    print("\n" + "=" * 55)
    print("TRAINING COMPLETE")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation mIoU: {best_val_miou:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print("=" * 55)


if __name__ == "__main__":
    main()