import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import transforms

from PIL import Image
from torch.utils.data import Dataset
import pandas as pd

CELEBA_DIR = Path(__file__).resolve().parent / "celeba"

class CelebADataset(Dataset):
    def __init__(self,
                 img_dir=CELEBA_DIR / "img/img_align_celeba_png",
                 csv_annotation=CELEBA_DIR / "celeba_parsed_annotations.csv",
                 filenames=None, # if is not null should bne a list. Dataset would be created only with specified files
                 transform=None
    ):
        self.img_dir = img_dir
        self.csv_annotation = csv_annotation
        self.transform = transform

        annotations = pd.read_csv(self.csv_annotation)
        if filenames is not None:
            filename_list = list(filenames)
            filename_set = set(filename_list)

            # Filter only by files mentioned as the argument (do not include all the files)
            annotations = annotations[annotations["image"].isin(filename_set)].copy()

            # preserve the exact order of `filenames`
            order = {name: i for i, name in enumerate(filename_list)}
            annotations["_order"] = annotations["image"].map(order)
            annotations = (
                annotations.sort_values("_order")
                .drop(columns=["_order"])
            )
        self.annotations = annotations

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
        else:
            img = transforms.ToTensor()(img)

        return {
            "img": img,
            "attributes": attributes
        }


def celeba_dataset_split(partitioning_file=CELEBA_DIR / "Eval/list_eval_partition.txt"):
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

def balance_celeba_subset(filenames, fraction=0.5, csv_annotation=CELEBA_DIR / "celeba_parsed_annotations.csv", seed=42):
    df = pd.read_csv(csv_annotation)
    df = df[df["image"].isin(set(filenames))]

    groups = df.groupby(["male", "smiling"])
    per_group = int(len(df) * fraction) // 4

    smallest = groups.size().min()
    if per_group > smallest:
        print(f"Only {smallest} images in the smallest group, using that")
        per_group = smallest

    sampled = groups.sample(n=per_group, random_state=seed)
    return sampled["image"].sample(frac=1, random_state=seed).tolist()

# explroation of data and data analysis
def explore_celeba_dataset(ds):
    print("Length:", len(ds))
    print("Columns:", list(ds.annotations.columns))

    sample = ds[0]
    img = sample["img"]
    attrs = sample["attributes"]
    print("Attributes:", attrs, attrs.dtype, attrs.shape)
    if hasattr(img, "shape"):
        print("Sample img shape:", img.shape, img.dtype)
    else:
        print("Sample img type:", type(img), getattr(img, "size", None))

    # Fast exact distribution from annotations DataFrame
    attr_cols = ["male", "smiling"]
    df = ds.annotations[attr_cols]
    total = len(df)

    print("\nPer-attribute positive counts & percentages:")
    for col in attr_cols:
        pos = int((df[col] == 1).sum())
        neg = int((df[col] == 0).sum())
        print(f"  {col:<10} | 1: {pos:>6} ({pos/total*100:6.2f}%) | 0: {neg:>6} ({neg/total*100:6.2f}%)")

    # Joint (4-class) distribution: (male, smiling)
    combo_counts = (
        df.groupby(attr_cols, dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    combo_counts["pct"] = combo_counts["count"] / total * 100
    print("\nJoint (male, smiling) distribution:")
    print(combo_counts.to_string(index=False))

    return df, combo_counts

def plot_celeba_distributions(df, combo_counts, dataset_name):
    attr_cols = ["male", "smiling"]
    total = len(df)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: stacked 0 vs 1 percentages per attribute
    pos_pcts = [(df[c] == 1).mean() * 100 for c in attr_cols]
    neg_pcts = [(df[c] == 0).mean() * 100 for c in attr_cols]

    axes[0].bar(attr_cols, neg_pcts, label="0 (absent)")
    axes[0].bar(attr_cols, pos_pcts, bottom=neg_pcts, label="1 (present)")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Attribute Balance (0 vs 1)")
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    for i, p in enumerate(pos_pcts):
        axes[0].text(i, neg_pcts[i] + p / 2, f"{p:.1f}%", ha="center", va="center", color="white", fontweight="bold")

    # Right: joint combinations with counts & percentages
    labels = [f"male={int(r.male)}, smiling={int(r.smiling)}" for r in combo_counts.itertuples()]
    counts = combo_counts["count"].tolist()
    pcts = combo_counts["pct"].tolist()

    bars = axes[1].bar(labels, counts)
    axes[1].set_ylabel("Sample Count")
    axes[1].set_title("Joint Attribute Combinations")
    axes[1].tick_params(axis="x", rotation=20)
    for bar, c, p in zip(bars, counts, pcts):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{c}\n({p:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.title(f"{dataset_name} distribution plot")
    plt.tight_layout()
    plt.show()

# ############################################################################################################
if __name__ == "__main__":
    partition_path = CELEBA_DIR / "Eval/list_eval_partition.txt"
    updated_lines = []
    with partition_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            image_name, split_id = parts[0], parts[1]
            png_name = str(Path(image_name).with_suffix(".png"))
            updated_lines.append(f"{png_name} {split_id}\n")

    # Write to a temporary file first, so an interrupted run cannot truncate the original
    tmp_path = partition_path.with_suffix(".tmp")
    tmp_path.write_text("".join(updated_lines), encoding="utf-8")
    os.replace(tmp_path, partition_path)
    print("Splitting original CelebA into parts")
    train, val, test = celeba_dataset_split()
    train = balance_celeba_subset(train)
    val = balance_celeba_subset(val)

    train_ds = CelebADataset(filenames=train)
    val_ds = CelebADataset(filenames=val)
    test_ds = CelebADataset(filenames=test)
    print(f"train: {len(train_ds)} | val: {len(val_ds)} | test: {len(test_ds)}")
    #
    print("Analyzing datasets")
    print("Analyzing train subdataset")
    train_ds, train_counts = explore_celeba_dataset(train_ds)
    plot_celeba_distributions(train_ds, train_counts, "train dataset")

    print("Analyzing val subdataset")
    val_ds, val_counts = explore_celeba_dataset(val_ds)
    plot_celeba_distributions(val_ds, val_counts, "val dataset")

    print("Analyzing test subdataset")
    test_ds, test_counts = explore_celeba_dataset(test_ds)
    plot_celeba_distributions(test_ds, test_counts, "test dataset")
    # #


