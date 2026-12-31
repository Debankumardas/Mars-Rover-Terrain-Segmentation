import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


DATA_PATH = Path(
    "data/raw/train-00000-of-00013.parquet"
)

PATTERN = re.compile(
    r"^([A-Z]{3})_(\d+)EDR_"
    r"(F\d+)([A-Z]+)_?(\d+)M1\.JPG$"
)


def report_groups(name, groups):
    sizes = sorted(
        (len(paths) for paths in groups.values()),
        reverse=True,
    )

    repeated = sum(
        size for size in sizes if size > 1
    )

    print(f"\n{name}")
    print(f"  Unique groups: {len(sizes)}")
    print(
        f"  Singleton groups: "
        f"{sum(size == 1 for size in sizes)}"
    )
    print(f"  Largest group: {sizes[0]}")
    print(f"  Samples in repeated groups: {repeated}")
    print(f"  Largest 10 groups: {sizes[:10]}")

    print("  Examples of repeated groups:")

    shown = 0

    for key, paths in groups.items():
        if len(paths) > 1:
            print(f"    {key}: {len(paths)}")

            for path in paths[:3]:
                print(f"      {path}")

            shown += 1

            if shown == 5:
                break

    if shown == 0:
        print("    None")


def main():
    parquet = pq.ParquetFile(DATA_PATH)

    candidates = {
        "Prefix + numeric field": defaultdict(list),
        "Prefix + F field": defaultdict(list),
        "Prefix + camera field": defaultdict(list),
        "Prefix + F field + camera field": defaultdict(list),
    }

    unmatched = []
    labeled_count = 0

    for batch in parquet.iter_batches(
        batch_size=256,
        columns=["image.path", "has_labels"],
    ):
        for row in batch.to_pylist():
            if not row["has_labels"]:
                continue

            labeled_count += 1

            path = (row.get("image") or {}).get("path")

            if not path:
                unmatched.append("Missing path")
                continue

            match = PATTERN.fullmatch(path)

            if not match:
                unmatched.append(path)
                continue

            (
                prefix,
                numeric,
                f_field,
                camera_type,
                camera_number,
            ) = match.groups()

            camera = (camera_type, camera_number)

            candidates[
                "Prefix + numeric field"
            ][(prefix, numeric)].append(path)

            candidates[
                "Prefix + F field"
            ][(prefix, f_field)].append(path)

            candidates[
                "Prefix + camera field"
            ][(prefix, camera)].append(path)

            candidates[
                "Prefix + F field + camera field"
            ][
                (prefix, f_field, camera)
            ].append(path)

    print("=" * 50)
    print("CANDIDATE GROUPING AUDIT")
    print("=" * 50)

    print(f"Labeled samples: {labeled_count}")
    print(f"Unmatched filenames: {len(unmatched)}")

    for name, groups in candidates.items():
        if groups:
            report_groups(name, groups)

    if unmatched:
        print("\nFirst 10 unmatched filenames:")

        for path in unmatched[:10]:
            print(f"  {path}")


if __name__ == "__main__":
    main()