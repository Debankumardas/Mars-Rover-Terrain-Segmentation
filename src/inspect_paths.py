from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


DATA_PATH = Path("data/raw/train-00000-of-00013.parquet")


def main():
    parquet = pq.ParquetFile(DATA_PATH)

    prefixes = Counter()
    labeled_prefixes = Counter()
    filename_lengths = Counter()
    missing_paths = 0
    duplicate_paths = 0

    seen_paths = set()
    examples = []

    columns = [
        "image.path",
        "has_labels",
    ]

    for batch in parquet.iter_batches(
        batch_size=256,
        columns=columns,
    ):
        for row in batch.to_pylist():
            image = row.get("image") or {}
            path = image.get("path")

            if not path:
                missing_paths += 1
                continue

            filename = Path(path).name
            prefix = filename[:3]

            prefixes[prefix] += 1
            filename_lengths[len(filename)] += 1

            if row["has_labels"]:
                labeled_prefixes[prefix] += 1

            if path in seen_paths:
                duplicate_paths += 1

            seen_paths.add(path)

            if len(examples) < 25:
                examples.append(filename)

    print("=" * 50)
    print("FILENAME AUDIT")
    print("=" * 50)

    print("\nFilename prefixes:")
    for prefix, count in prefixes.most_common():
        print(f"  {prefix}: {count}")

    print("\nLabeled filename prefixes:")
    for prefix, count in labeled_prefixes.most_common():
        print(f"  {prefix}: {count}")

    print("\nFilename lengths:")
    for length, count in sorted(
        filename_lengths.items()
    ):
        print(f"  {length}: {count}")

    print(f"\nMissing paths: {missing_paths}")
    print(f"Duplicate paths: {duplicate_paths}")
    print(f"Unique paths: {len(seen_paths)}")

    print("\nFirst 25 available filenames:")
    for filename in examples:
        print(f"  {filename}")


if __name__ == "__main__":
    main()
    