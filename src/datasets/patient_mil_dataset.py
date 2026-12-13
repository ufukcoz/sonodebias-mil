from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class PatientBagDataset(Dataset):
    """One item is a patient's bag of inpainted ultrasound frames."""

    def __init__(
        self,
        csv_path: str | Path,
        image_root: str | Path,
        patient_ids: Optional[list] = None,
        transform: Optional[Callable] = None,
        max_bag_size: Optional[int] = None,
    ) -> None:
        self.image_root = Path(image_root)
        self.df = pd.read_csv(csv_path)

        if patient_ids is not None:
            allowed = set(patient_ids)
            self.df = self.df[self.df["patient_id"].isin(allowed)].copy()

        self.patient_ids = sorted(self.df["patient_id"].unique().tolist())
        self.transform = transform
        self.max_bag_size = max_bag_size

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, index: int):
        import torch

        patient_id = self.patient_ids[index]
        bag_df = self.df[self.df["patient_id"] == patient_id]

        matched = bag_df["matched_r2_anomaly_label"].replace("unmatched", pd.NA)
        matched = matched.dropna()
        if len(matched) > 0:
            label_name = matched.mode().iloc[0]
        else:
            label_name = bag_df["remark_tag"].mode().iloc[0]
        label = 1 if label_name in {"abnormal", "abnormal_candidate"} else 0

        paths = bag_df["rel_path"].drop_duplicates().tolist()
        if self.max_bag_size is not None and len(paths) > self.max_bag_size:
            import random

            paths = random.sample(paths, self.max_bag_size)

        images = []
        for rel_path in paths:
            path = self.image_root / rel_path
            image = Image.open(path).convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
            images.append(image)

        bag = torch.stack(images)
        return bag, torch.tensor(label, dtype=torch.float32), patient_id
