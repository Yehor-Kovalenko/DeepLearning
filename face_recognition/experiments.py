import time

import torch
from torch import nn

from face_recognition.model import DEVICE, CustomCNN


def build_model_from_config_params(img_size=[178, 218], channels=[32], pooling=1):
    in_ch = 3
    layers = []
    for out_ch in channels:
        layers += [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ]
        in_ch = out_ch
    layers.append(nn.AdaptiveAvgPool2d((pooling, pooling)))

    classifier = nn.Sequential(
        nn.Linear(in_ch * pooling * pooling, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 16), nn.ReLU(),
        nn.Linear(16, 2),
    )
    return CustomCNN(3 * img_size[0] * img_size[1], nn.Sequential(*layers), classifier).to(DEVICE)

def evaluate(model, loss_fn, loader):
    model.eval()
    total_loss, total, exact = 0, 0, 0
    correct = torch.zeros(2, device=DEVICE)

    with torch.no_grad():
        for data in loader:
            X = data["img"].to(DEVICE)
            y = data["attributes"].to(DEVICE)

            pred = model(X)
            total_loss += loss_fn(pred, y).item()
            pred_label = (torch.sigmoid(pred) >= 0.5).float()

            correct += (pred_label == y).sum(dim=0)
            exact += (pred_label == y).all(dim=1).sum().item()
            total += y.size(0)

    return {
        "exact": exact / total,
        "male": (correct[0] / total).item(),
        "smiling": (correct[1] / total).item(),
        "loss": total_loss / len(loader),
    }

def train_one_epoch(model, optimizer, loss_fn, loader):
    model.train()
    total_loss, total, exact = 0, 0, 0
    correct = torch.zeros(2, device=DEVICE)
    start = time.time()

    for batch, data in enumerate(loader):
        X = data["img"].to(DEVICE)
        y = data["attributes"].to(DEVICE)

        pred = model(X)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred_label = (torch.sigmoid(pred) >= 0.5).float() # Multi-label predictions
        correct += (pred_label == y).sum(dim=0) # separate accuracyies for each of attributes
        exact += (pred_label == y).all(dim=1).sum().item() # Exact-match accuracy (all or nothing basically)
        total += y.size(0)

        if batch % 100 == 0:
            elapsed = time.time() - start
            per_batch = elapsed / (batch + 1)
            remaining = per_batch * (len(loader) - batch - 1)
            print(f"batch {batch + 1}/{len(loader)} | loss: {loss.item():.4f} | "
                  f"{per_batch:.2f} s/batch | elapsed: {elapsed / 60:.1f} min | "
                  f"left: {remaining / 60:.1f} min")

    return {
        "exact": exact / total,
        "male": (correct[0] / total).item(),
        "smiling": (correct[1] / total).item(),
        "loss": total_loss / len(loader),
    }

## umap
def extract_representations_for_layer(model, loader, layer="feature_extraction"):
    model.eval()
    features, labels = [], []

    with torch.no_grad():
        for data in loader:
            X = data["img"].to(DEVICE)

            f = torch.flatten(model.feature_extractor(X), 1)
            if layer == "classification":
                f = model.classifier[:-1](f) # except for the last layer(where we get the final classes)

            features.append(f.cpu())
            labels.append(data["attributes"])

    return torch.cat(features).numpy(), torch.cat(labels).numpy()