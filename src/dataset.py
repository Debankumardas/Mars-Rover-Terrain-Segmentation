import io
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset


DATA_PATH = Path("data/raw/train-00000-of-00013.parquet")

VALID_CLASSES = {0, 1, 2, 3, 255}


def decode_pil(data):
    if data is None or data["bytes"] is None:
        raise ValueError("Missing image bytes")

    with Image.open(io.BytesIO(data["bytes"])) as image:
        return image.copy()


class MarsTerrainDataset(Dataset):
    def __init__(
        self,
        parquet_path=DATA_PATH,
        image_size=256,
    ):
        self.parquet_path = Path(parquet_path)
        self.image_size = image_size

        self.parquet = pq.ParquetFile(self.parquet_path)

        self.samples = []
        self.row_group_offsets = [0]

        self.cached_group_id = None
        self.cached_rows = None

        self._build_index()

    def _build_index(self):
        for group_id in range(self.parquet.num_row_groups):
            table = self.parquet.read_row_group(
                group_id,
                columns=["label_mask", "has_labels"],
            )

            rows = table.to_pylist()

            for local_id, row in enumerate(rows):
                if not row["has_labels"]:
                    continue

                mask = np.array(
                    decode_pil(row["label_mask"])
                )

                if np.all(mask == 255):
                    continue

                self.samples.append(
                    (group_id, local_id)
                )

            self.row_group_offsets.append(
                self.row_group_offsets[-1]
                + len(rows)
            )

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
        group_id, local_id = self.samples[index]

        rows = self._load_row_group(group_id)
        row = rows[local_id]

        image = decode_pil(row["image"])
        mask = decode_pil(row["label_mask"])

        if mask.mode != "L":
            raise ValueError(
                f"Unexpected mask mode: {mask.mode}"
            )

        # Image: bilinear interpolation
        image = image.convert("L").resize(
            (self.image_size, self.image_size),
            resample=Image.Resampling.BILINEAR,
        )

        # Mask: nearest-neighbor interpolation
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
                f"Unexpected mask classes: {unexpected}"
            )

        image_tensor = torch.from_numpy(
            image_array
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(
            mask_array
        )

        return image_tensor, mask_tensor


if __name__ == "__main__":
    print("Building Mars Terrain Dataset...")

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
    