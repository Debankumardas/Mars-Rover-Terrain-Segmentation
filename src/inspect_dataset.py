import io
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


DATA_PATH = Path("data/raw/train-00000-of-00013.parquet")

VALID_CLASSES = {0, 1, 2, 3, 255}


def decode_image(data):
    if data is None or data["bytes"] is None:
        raise ValueError("Missing image bytes")

    with Image.open(io.BytesIO(data["bytes"])) as image:
        return np.array(image)


def main():
    parquet = pq.ParquetFile(DATA_PATH)

    counts = Counter()
    image_shapes = Counter()
    image_modes = Counter()

    failures = []
    unexpected_values = set()

    total = 0
    labeled = 0
    valid_pairs = 0
    fully_ignored = 0

    columns = ["image", "label_mask", "has_labels"]

    for batch in parquet.iter_batches(
        batch_size=16,
        columns=columns,
    ):
        for row in batch.to_pylist():
            row_id = total
            total += 1

            if not row["has_labels"]:
                continue

            labeled += 1

            try:
                image = decode_image(row["image"])
                mask = decode_image(row["label_mask"])

                if mask.ndim != 2:
                    raise ValueError(
                        f"Invalid mask shape: {mask.shape}"
                    )

                if image.shape[:2] != mask.shape:
                    raise ValueError(
                        f"Shape mismatch: "
                        f"image={image.shape}, mask={mask.shape}"
                    )

                values, frequencies = np.unique(
                    mask,
                    return_counts=True,
                )

                observed = set(map(int, values))
                unexpected_values.update(
                    observed - VALID_CLASSES
                )

                counts.update(
                    {
                        int(v): int(f)
                        for v, f in zip(values, frequencies)
                    }
                )

                image_shapes[image.shape] += 1

                if image.ndim == 2:
                    image_modes["Grayscale"] += 1
                elif image.ndim == 3:
                    image_modes[
                        f"{image.shape[2]} channels"
                    ] += 1

                if np.all(mask == 255):
                    fully_ignored += 1

                valid_pairs += 1

            except Exception as error:
                failures.append((row_id, str(error)))

    print("=" * 50)
    print("DATASET VALIDATION REPORT")
    print("=" * 50)

    print(f"Total samples: {total}")
    print(f"Labeled samples: {labeled}")
    print(f"Readable matching pairs: {valid_pairs}")
    print(f"Failed pairs: {len(failures)}")
    print(f"Fully ignored masks: {fully_ignored}")

    print("\nImage shapes:")
    for shape, count in image_shapes.items():
        print(f"  {shape}: {count}")

    print("\nImage modes:")
    for mode, count in image_modes.items():
        print(f"  {mode}: {count}")

    print("\nUnexpected mask values:")
    print(f"  {sorted(unexpected_values)}")

    print("\nPixel counts:")
    for value, count in sorted(counts.items()):
        print(f"  Class {value}: {count:,}")

    print("\nFirst 10 failures:")
    for row_id, error in failures[:10]:
        print(f"  Row {row_id}: {error}")

    if not failures:
        print("  None")


if __name__ == "__main__":
    main()