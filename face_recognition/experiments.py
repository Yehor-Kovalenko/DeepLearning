import torch

from face_recognition.model import DEVICE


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
            print(f"loss: {loss.item():>7f} [{total:>5d}/{len(loader.dataset):>5d}]")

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