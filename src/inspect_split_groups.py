from collections import Counter
from pathlib import Path
import re

import pyarrow.parquet as pq


DATA_PATH = Path("data/raw/train-00000-of-00013.parquet")

FILENAME_PATTERN = re.compile(
    r"^([A-Z]{3})_(\d+)EDR_"
    r"(F)(\d{3})(\d{4})"
    r"([A-Z]+)_?(\d+)M1\.JPG$"
)


def main():
    parquet_file = pq.ParquetFile(DATA_PATH)

    sites = Counter()
    drives = Counter()
    site_drives = Counter()

    eligible = 0
    skipped_unlabeled = 0
    skipped_empty = 0
    unmatched = []

    for group_index in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(
            group_index,
            columns=["image", "label_mask", "has_labels"],
        )

        for row in table.to_pylist():
            if not row["has_labels"]:
                skipped_unlabeled += 1
                continue

            mask_data = row["label_mask"]

            if not mask_data or not mask_data.get("bytes"):
                skipped_empty += 1
                continue

            # Reuse the exact eligibility criterion from dataset.py.
            # Fully ignored masks must not enter the final split.
            from io import BytesIO

            import numpy as np
            from PIL import Image

            mask = np.array(
                Image.open(BytesIO(mask_data["bytes"]))
            )

            if not np.any(mask != 255):
                skipped_empty += 1
                continue

            filename = (row["image"] or {}).get("path")

            match = FILENAME_PATTERN.fullmatch(filename or "")

            if match is None:
                unmatched.append(filename)
                continue

            (
                instrument,
                clock,
                sampling,
                site,
                drive,
                camera_type,
                camera_number,
            ) = match.groups()

            eligible += 1

            sites[site] += 1
            drives[(site, drive)] += 1
            site_drives[(instrument, site, drive)] += 1

    print("=" * 50)
    print("SPLIT GROUP AUDIT")
    print("=" * 50)

    print(f"Eligible samples: {eligible}")
    print(f"Unlabeled samples: {skipped_unlabeled}")
    print(f"Missing or fully ignored masks: {skipped_empty}")
    print(f"Unmatched eligible filenames: {len(unmatched)}")

    print("\n--- Site grouping ---")
    print(f"Unique sites: {len(sites)}")
    print(f"Largest site: {max(sites.values(), default=0)}")
    print("Top 10 sites:", sites.most_common(10))

    print("\n--- Site + drive grouping ---")
    print(f"Unique site-drive pairs: {len(drives)}")
    print(f"Largest group: {max(drives.values(), default=0)}")
    print("Top 10:", drives.most_common(10))

    print("\n--- Instrument + site + drive grouping ---")
    print(f"Unique groups: {len(site_drives)}")
    print(
        f"Largest group: "
        f"{max(site_drives.values(), default=0)}"
    )
    print("Top 10:", site_drives.most_common(10))

    assert eligible == 1022, (
        f"Expected 1022 eligible samples, found {eligible}"
    )

    assert not unmatched, unmatched


if __name__ == "__main__":
    main()