import csv
import io
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset


DATA_PATH = Path(
    "data/raw/train-00000-of-00013.parquet"
)

SPLIT_PATH = Path(
    "data/splits/train_val_split.csv"
)

VALID_CLASSES = {0, 1, 2, 3, 255}


def decode_pil(data):
    if not data or not data.get("bytes"):
        raise ValueError("Missing image bytes")

    with Image.open(
        io.BytesIO(data["bytes"])
    ) as image:
        return image.copy()


class MarsTerrainDataset(Dataset):
    def __init__(
        self,
        parquet_path=DATA_PATH,
        image_size=256,
        split=None,
        split_csv=SPLIT_PATH,
    ):
        if split not in (None, "train", "val"):
            raise ValueError(
                "split must be None, 'train', or 'val'"
            )

        self.parquet_path = Path(parquet_path)
        self.image_size = image_size
        self.split = split

        self.parquet = pq.ParquetFile(
            self.parquet_path
        )

        # Each sample:
        # (group_id, local_id, absolute_row_index)
        self.samples = []

        self.cached_group_id = None
        self.cached_rows = None

        # None preserves the original unsplit behavior.
        self.manifest = (
            self._load_manifest(split_csv)
            if split is not None
            else None
        )

        self._build_index()

    def _load_manifest(self, csv_path):
        csv_path = Path(csv_path)

        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Split manifest not found: {csv_path}"
            )

        manifest = {}

        with csv_path.open(
            encoding="utf-8",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            required = {
                "row_index",
                "filename",
                "split",
            }

            if not reader.fieldnames or not required.issubset(
                reader.fieldnames
            ):
                raise ValueError(
                    "Invalid split CSV columns"
                )

            for row in reader:
                row_index = int(row["row_index"])

                if row_index < 0:
                    raise ValueError(
                        f"Invalid row index: {row_index}"
                    )

                if row_index in manifest:
                    raise ValueError(
                        f"Duplicate row index: {row_index}"
                    )

                if row["split"] not in {"train", "val"}:
                    raise ValueError(
                        f"Invalid split: {row['split']}"
                    )

                if not row["filename"]:
                    raise ValueError(
                        f"Missing filename at {row_index}"
                    )

                manifest[row_index] = {
                    "filename": row["filename"],
                    "split": row["split"],
                }

        if not manifest:
            raise ValueError("Empty split manifest")

        return manifest

    def _build_index(self):
        eligible_indices = set()
        seen_indices = set()
        absolute_offset = 0

        for group_id in range(
            self.parquet.num_row_groups
        ):
            table = self.parquet.read_row_group(
                group_id,
                columns=[
                    "image",
                    "label_mask",
                    "has_labels",
                ],
            )

            rows = table.to_pylist()

            for local_id, row in enumerate(rows):
                absolute_id = (
                    absolute_offset + local_id
                )

                if not row["has_labels"]:
                    continue

                mask_data = row["label_mask"]

                if not mask_data or not mask_data.get(
                    "bytes"
                ):
                    continue

                mask = np.array(
                    decode_pil(mask_data)
                )

                if not np.any(mask != 255):
                    continue

                eligible_indices.add(absolute_id)

                # Preserve the original unsplit dataset.
                if self.manifest is None:
                    self.samples.append(
                        (
                            group_id,
                            local_id,
                            absolute_id,
                        )
                    )
                    continue

                if absolute_id not in self.manifest:
                    raise ValueError(
                        f"Eligible row missing from CSV: "
                        f"{absolute_id}"
                    )

                record = self.manifest[absolute_id]
                filename = (row["image"] or {}).get(
                    "path"
                )

                if filename != record["filename"]:
                    raise ValueError(
                        f"Filename mismatch at row "
                        f"{absolute_id}: "
                        f"{filename} != "
                        f"{record['filename']}"
                    )

                seen_indices.add(absolute_id)

                if record["split"] == self.split:
                    self.samples.append(
                        (
                            group_id,
                            local_id,
                            absolute_id,
                        )
                    )

            absolute_offset += len(rows)

        # Check the entire manifest, not just the
        # requested partition.
        if self.manifest is not None:
            if seen_indices != set(self.manifest):
                missing = set(self.manifest) - seen_indices

                raise ValueError(
                    f"Manifest contains ineligible or "
                    f"nonexistent rows: "
                    f"{sorted(missing)[:10]}"
                )

            if eligible_indices != set(self.manifest):
                raise ValueError(
                    "Manifest does not exactly match "
                    "eligible parquet rows"
                )

            if not self.samples:
                raise ValueError(
                    f"No samples found for {self.split}"
                )

    @property
    def row_indices(self):
        return [
            absolute_id
            for _, _, absolute_id in self.samples
        ]

    def _load_row_group(self, group_id):
        if self.cached_group_id != group_id:
            table = self.parquet.read_row_group(
                group_id,
                columns=["image", "label_mask"],
            )

            self.cached_rows = table.to_pylist()
            self.cached_group_id = group_id

        return self.cached_rows

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        group_id, local_id, _ = self.samples[index]

        rows = self._load_row_group(group_id)
        row = rows[local_id]

        image = decode_pil(row["image"])
        mask = decode_pil(row["label_mask"])

        if mask.mode != "L":
            raise ValueError(
                f"Unexpected mask mode: {mask.mode}"
            )

        image = image.convert("L").resize(
            (self.image_size, self.image_size),
            resample=Image.Resampling.BILINEAR,
        )

        mask = mask.resize(
            (self.image_size, self.image_size),
            resample=Image.Resampling.NEAREST,
        )

        image_array = np.array(
            image,
            dtype=np.float32,
        ) / 255.0

        mask_array = np.array(
            mask,
            dtype=np.int64,
        )

        unexpected = (
            set(np.unique(mask_array).tolist())
            - VALID_CLASSES
        )

        if unexpected:
            raise ValueError(
                f"Unexpected mask classes: "
                f"{unexpected}"
            )

        image_tensor = torch.from_numpy(
            image_array
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(
            mask_array
        )

        return image_tensor, mask_tensor


if __name__ == "__main__":
    dataset = MarsTerrainDataset()

    print(f"Dataset length: {len(dataset)}")

    image, mask = dataset[0]

    print(f"Image shape: {image.shape}")
    print(f"Mask shape: {mask.shape}")

    print(f"Image dtype: {image.dtype}")
    print(f"Mask dtype: {mask.dtype}")

    print(f"Image min: {image.min().item():.4f}")
    print(f"Image max: {image.max().item():.4f}")

    print(
        "Unique mask values:",
        torch.unique(mask).tolist(),
    )

    assert len(dataset) == 1022
    assert image.shape == (1, 256, 256)
    assert mask.shape == (256, 256)

    assert image.dtype == torch.float32
    assert mask.dtype == torch.int64

    assert image.min() >= 0
    assert image.max() <= 1

    assert set(torch.unique(mask).tolist()).issubset(
        VALID_CLASSES
    )

    print("Dataset sample test successful!")