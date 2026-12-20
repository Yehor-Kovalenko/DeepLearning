import os
import torch

from PIL import Image
from torch.utils.data import Dataset
import pandas as pd

class CelebADataset(Dataset):
    def __init__(self, img_dir="./celeba/img/img_celeba", csv_annotation="./celeba/celeba_parsed_annotation.csv", transform=None):
        self.img_dir = img_dir
        self.csv_annotation = csv_annotation
        self.transform = transform

        self.annotations = pd.read_csv(self.csv_annotation)

    def __len__(self):
        return self.annotations.shape[0]

    def __getitem__(self, idx):
        row = self.annotations.iloc[idx]
        return self._retrieve_img_info(row)

    def get_by_filename(self, filename):
        rows = self.annotations[self.annotations["image"] == filename]
        if rows.empty:
            raise ValueError(f"Image '{filename}' not found in annotations.")

        return self._retrieve_img_info(rows.iloc[0])

    def _retrieve_img_info(self, row):
        attributes = torch.tensor([row["male"], row["smiling"]], dtype=torch.float32)

        # conversions and transformations
        with Image.open(os.path.join(self.img_dir, row["image"])) as img:
            img = img.convert("RGB")

        if self.transform:
            img = self.transform(img)

        return {
            "img": img,
            "attributes": attributes
        }


def celeba_dataset_split(partitioning_file="./celeba/Eval/list_eval_partition.txt"):
    partitions = pd.read_csv(
        partitioning_file,
        sep=r"\s+",
        header=None,
        names=["image", "split"]
    )
    train_images = partitions[partitions["split"] == 0]["image"].tolist()
    val_images = partitions[partitions["split"] == 1]["image"].tolist()
    test_images = partitions[partitions["split"] == 2]["image"].tolist()

    return train_images, val_images, test_images

celeba_dataset_split()