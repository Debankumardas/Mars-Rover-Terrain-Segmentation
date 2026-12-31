from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import csv
import random
import re

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


DATA_PATH = Path("data/raw/train-00000-of-00013.parquet")
OUTPUT_PATH = Path("data/splits/train_val_split.csv")

SEED = 42
VAL_RATIO = 0.20

FILENAME_PATTERN = re.compile(
    r"^([A-Z]{3})_(\d+)EDR_"
    r"(F)(\d{3})(\d{4})"
    r"([A-Z]+)_?(\d+)M1\.JPG$"
)


def main():
    parquet_file = pq.ParquetFile(DATA_PATH)

    groups = defaultdict(list)
    row_index = 0

    # Collect eligible samples.
    for group_index in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(
            group_index,
            columns=["image", "label_mask", "has_labels"],
        )

        for row in table.to_pylist():
            current_index = row_index
            row_index += 1

            if not row["has_labels"]:
                continue

            mask_data = row["label_mask"]

            if not mask_data or not mask_data.get("bytes"):
                continue

            mask = np.array(
                Image.open(BytesIO(mask_data["bytes"]))
            )

            if not np.any(mask != 255):
                continue

            filename = (row["image"] or {}).get("path")
            match = FILENAME_PATTERN.fullmatch(filename or "")

            if match is None:
                raise ValueError(
                    f"Unmatched filename: {filename}"
                )

            (
                instrument,
                clock,
                sampling,
                site,
                drive,
                camera_type,
                camera_number,
            ) = match.groups()

            unique_values = set(np.unique(mask).tolist())

            unexpected = unique_values - {0, 1, 2, 3, 255}

            if unexpected:
                raise ValueError(
                    f"Unexpected mask values: {unexpected}"
                )

            groups[(site, drive)].append({
                "row_index": current_index,
                "filename": filename,
                "site": site,
                "drive": drive,
                "classes": unique_values - {255},
            })

    all_samples = [
        sample
        for samples in groups.values()
        for sample in samples
    ]

    assert len(all_samples) == 1022, (
        f"Expected 1022 eligible samples, "
        f"found {len(all_samples)}"
    )

    # Shuffle whole groups, never individual samples.
    group_keys = sorted(groups.keys())

    rng = random.Random(SEED)
    rng.shuffle(group_keys)

    target_val = round(len(all_samples) * VAL_RATIO)

    # Select the shuffled group prefix closest
    # to the requested validation size.
    cumulative = [0]

    for key in group_keys:
        cumulative.append(
            cumulative[-1] + len(groups[key])
        )

    cut = min(
        range(1, len(group_keys)),
        key=lambda i: abs(
            cumulative[i] - target_val
        ),
    )

    val_groups = set(group_keys[:cut])
    train_groups = set(group_keys[cut:])

    train_samples = []
    val_samples = []

    for key, samples in groups.items():
        if key in val_groups:
            val_samples.extend(samples)
        elif key in train_groups:
            train_samples.extend(samples)
        else:
            raise RuntimeError(f"Unassigned group: {key}")

    # Leakage checks.
    train_indices = {
        s["row_index"] for s in train_samples
    }

    val_indices = {
        s["row_index"] for s in val_samples
    }

    assert train_indices.isdisjoint(val_indices)
    assert train_groups.isdisjoint(val_groups)

    assert train_indices | val_indices == {
        s["row_index"] for s in all_samples
    }

    assert len(train_samples) > len(val_samples), (
        "Training set must be larger than validation set"
    )

    assert abs(
        len(val_samples) / len(all_samples) - VAL_RATIO
    ) <= 0.02, "Validation ratio differs from target by over 2%"

    assert len(train_samples) + len(val_samples) == len(all_samples)

    assert len(train_groups) + len(val_groups) == len(groups)

    # Class presence audit.
    def class_presence(samples):
        counts = Counter()

        for sample in samples:
            counts.update(sample["classes"])

        return counts

    train_classes = class_presence(train_samples)
    val_classes = class_presence(val_samples)

    # Every terrain class must occur in both sets.
    for class_id in range(4):
        assert train_classes[class_id] > 0
        assert val_classes[class_id] > 0

    # Save deterministic manifest.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    for split_name, samples in [
        ("train", train_samples),
        ("val", val_samples),
    ]:
        for sample in samples:
            records.append({
                "row_index": sample["row_index"],
                "filename": sample["filename"],
                "site": sample["site"],
                "drive": sample["drive"],
                "split": split_name,
            })

    records.sort(key=lambda r: r["row_index"])

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "row_index",
                "filename",
                "site",
                "drive",
                "split",
            ],
        )

        writer.writeheader()
        writer.writerows(records)

    # Report.
    print("=" * 50)
    print("TRAIN / VALIDATION SPLIT AUDIT")
    print("=" * 50)

    print(f"Seed: {SEED}")
    print(f"Total eligible: {len(all_samples)}")
    print(f"Target validation: {target_val}")

    print("\n--- Samples ---")
    print(f"Training: {len(train_samples)}")
    print(f"Validation: {len(val_samples)}")
    print(
        f"Validation ratio: "
        f"{len(val_samples) / len(all_samples):.2%}"
    )

    print("\n--- Groups ---")
    print(f"Training groups: {len(train_groups)}")
    print(f"Validation groups: {len(val_groups)}")

    print("\n--- Leakage audit ---")
    print(
        "Sample overlap:",
        len(train_indices & val_indices),
    )
    print(
        "Group overlap:",
        len(train_groups & val_groups),
    )

    print("\n--- Class presence (number of masks) ---")

    for class_id in range(4):
        print(
            f"Class {class_id}: "
            f"train={train_classes[class_id]}, "
            f"val={val_classes[class_id]}"
        )

    print(f"\nSaved: {OUTPUT_PATH}")

    print("\nSplit validation successful.")


if __name__ == "__main__":
    main()