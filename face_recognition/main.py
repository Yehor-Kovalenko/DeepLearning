import copy
import random

import torch
from torch import nn
from torch.utils.data import DataLoader

from face_recognition.dataset import CelebADataset, celeba_dataset_split
from face_recognition.experiments import evaluate, train_one_epoch
from face_recognition.model import CustomCNN, DEVICE
from face_recognition.plotting.plotting import plot_metrics, plot_umap
#######
EPOCHS = 200
#######

random.seed(42)
train, val, test = celeba_dataset_split()
train = random.sample(train, 100)
val = random.sample(val, 100)
test = random.sample(test, 100)

train_dataset = CelebADataset(filenames=train)
val_dataset = CelebADataset(filenames=val)
test_dataset = CelebADataset(filenames=test)
#
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=True)

model = CustomCNN(
    input_size=3*178*218,
    feature_layers=nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),

        nn.AdaptiveAvgPool2d((4, 4))
    ),
    classifier=nn.Sequential(
        nn.Linear(4*4*32, 64),
        nn.ReLU(),
        nn.Linear(64, 16),
        nn.ReLU(),
        nn.Linear(16, 2)
    )).to(DEVICE)
loss_fn = nn.BCEWithLogitsLoss()
learning_rate=1e-3
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

#
val_history = []
train_history = []
#
best_train_metrics = None
best_val_metrics = None
best_train_model = None#(best train model)
best_val_model = None #(best test model)

print(f"Using device: {DEVICE}, starting training loop over {EPOCHS} epochs")
for e in range(EPOCHS):

    # Training
    train_metrics = train_one_epoch(model, optimizer=optimizer, loss_fn=loss_fn, loader=train_loader)
    train_history.append(train_metrics)
    print(f"Epoch {e} train: {train_metrics}")

    # evaluate
    val_metrics = evaluate(model, loss_fn=loss_fn, loader=val_loader)
    val_history.append(val_metrics)
    print(f"Epoch {e} validation: {val_metrics}")

    # Best model selection
    if best_val_metrics is None or val_metrics["exact"] > best_val_metrics["exact"]:
        best_val_metrics = val_metrics
        best_val_model = copy.deepcopy(model)

plot_metrics(
    metrics={
        "Exact match": [i["exact"] for i in train_history],
        "Male/Female": [i["male"] for i in train_history],
        "Smiling": [i["smiling"] for i in train_history],
    },
    labels=[f"{i+1}" for i in range(EPOCHS)],
    title="Training Accuracy",
    save_path="plotting/train_accuracy.png"
)

plot_metrics(
    metrics={
        "Exact match": [i["exact"] for i in val_history],
        "Male/Female": [i["male"] for i in val_history],
        "Smiling": [i["smiling"] for i in val_history],
    },
    labels=[f"{i+1}" for i in range(EPOCHS)],
    title="Validation Accuracy",
    save_path="plotting/val_accuracy.png"
)
plot_metrics(
    {
        "Train Loss": [i["loss"] for i in train_history],
        "Val Loss": [i["loss"] for i in val_history],
    },
    title="Loss Across Epochs",
    ylabel="BCE Loss",
    save_path="plotting/loss.png"
)

# plotting umap visualisations for feature extraction part
plot_umap(best_val_model, test_loader, layer="feature_extraction", save_path="plotting/umap_conv.png")
# plotting umap visualisations for classification part
plot_umap(best_val_model, test_loader, layer="classification", save_path="plotting/umap_classifier.png")

# saving
torch.save(
    best_train_model,
    "models/train_model.pth"
)
torch.save(
    best_val_model,
    "models/val_model.pth"
)