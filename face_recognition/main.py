import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

from face_recognition.dataset import CelebADataset, celeba_dataset_split
from face_recognition.model import CustomCNN, DEVICE
from face_recognition.plotting import plot_metrics

EPOCHS = 1
EXPERIMENTS_CUSTOM = {
    "baseline":   {},
}

train, val, test = celeba_dataset_split()
train= train[:1000]
test= test[:1000]

train_dataset = CelebADataset(filenames=train)
val_dataset = CelebADataset(filenames=val)
test_dataset = CelebADataset(filenames=test)
#


train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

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

best_metrics = None
best_train_metrics = None
best_train_model = None#(best train model)
best_model = None #(best test model)

train_exact_accs = []
train_male_accs = []
train_smiling_accs = []
train_losses = []
test_losses = []

test_exact_accs = []
test_male_accs = []
test_smiling_accs = []

print(f"Using device: {DEVICE}, starting training loop over {EPOCHS} epochs")
for e in range(EPOCHS):
    if e % 5 == 0:
        print(f"Epoch {e}")

    # Training
    model.train()

    train_correct = torch.zeros(2, device=DEVICE)
    train_exact_correct = 0
    train_total = 0
    train_loss = 0
    epoch_train_y_pred = []
    epoch_train_y_true = []

    for batch, data in enumerate(train_loader):
        X = data["img"].to(DEVICE)
        y = data["attributes"].to(DEVICE)

        pred = model(X)
        loss = loss_fn(pred, y)
        train_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Multi-label predictions
        pred_label = (torch.sigmoid(pred) >= 0.5).float()

        # separate accuracyies for each of attributes
        train_correct += (pred_label == y).sum(dim=0)

        # Exact-match accuracy (all or nothing basically)
        train_exact_correct += (pred_label == y).all(dim=1).sum().item()

        train_total += y.size(0)

        epoch_train_y_pred.extend(pred_label.cpu().numpy())
        epoch_train_y_true.extend(y.cpu().numpy())

        if batch % 100 == 0:
            current = (batch + 1) * len(X)
            print(
                f"loss: {loss.item():>7f} "
                f"[{current:>5d}/{len(train_dataset):>5d}]"
            )

    train_exact_acc = train_exact_correct / train_total
    train_male_acc = (train_correct[0] / train_total).item()
    train_smiling_acc = (train_correct[1] / train_total).item()
    train_loss = train_loss / len(train_loader)

    train_exact_accs.append(train_exact_acc)
    train_male_accs.append(train_male_acc)
    train_smiling_accs.append(train_smiling_acc)

    train_losses.append(train_loss)

    # Best  checks
    if best_train_metrics is None or train_exact_acc > best_train_metrics["train_exact_accuracy"]:
        best_train_y_pred = epoch_train_y_pred
        best_train_y_true = epoch_train_y_true

        best_train_model = model
        best_train_metrics = {
            "epoch": e + 1,
            "train_exact_accuracy": train_exact_acc,
            "train_male_accuracy": train_male_acc,
            "train_smiling_accuracy": train_smiling_acc,
        }

    # # Testing
    model.eval()

    test_loss = 0
    test_correct = torch.zeros(2, device=DEVICE)
    test_exact_correct = 0
    test_total = 0

    epoch_test_y_pred = []
    epoch_test_y_true = []

    with torch.no_grad():
        for data in test_loader:
            X = data["img"].to(DEVICE)
            y = data["attributes"].to(DEVICE)

            pred = model(X)
            test_loss += loss_fn(pred, y).item()

            pred_label = (torch.sigmoid(pred) >= 0.5).float()

            test_correct += (pred_label == y).sum(dim=0)
            test_exact_correct += (pred_label == y).all(dim=1).sum().item()

            test_total += y.size(0)

            epoch_test_y_pred.extend(pred_label.cpu().numpy())
            epoch_test_y_true.extend(y.cpu().numpy())

    test_loss /= len(test_loader)
    test_acc = test_correct / test_total

    test_exact_acc = test_exact_correct / test_total
    test_male_acc = (test_correct[0] / test_total).item()
    test_smiling_acc = (test_correct[1] / test_total).item()

    test_exact_accs.append(test_exact_acc)
    test_male_accs.append(test_male_acc)
    test_smiling_accs.append(test_smiling_acc)
    test_losses.append(test_loss)

    print(
        f"Test results:\n"
        f"Exact match: {test_exact_acc * 100:.2f}%\n"
        f"Male/Female: {test_male_acc * 100:.2f}%\n"
        f"Smiling: {test_smiling_acc * 100:.2f}%\n"
        f"Average loss: {test_loss:.6f}\n"
    )

    # Best model selection
    if (best_metrics is None or test_exact_acc > best_metrics["test_exact_accuracy"]
            or (
            test_exact_acc == best_metrics["test_exact_accuracy"]
            and test_loss < best_metrics["test_loss"]
    )
    ):
        best_model = model

        best_test_y_pred = epoch_test_y_pred
        best_test_y_true = epoch_test_y_true

        best_metrics = {
            "epoch": e + 1,
            "train_exact_accuracy": train_exact_acc,
            "train_male_accuracy": train_male_acc,
            "train_smiling_accuracy": train_smiling_acc,
            "test_exact_accuracy": test_exact_acc,
            "test_male_accuracy": test_male_acc,
            "test_smiling_accuracy": test_smiling_acc,
            "test_loss": test_loss,
            # "learning_rate": learning_rate,
        }

plot_metrics(
    metrics={
        "Exact match": train_exact_accs,
        "Male/Female": train_male_accs,
        "Smiling": train_smiling_accs,
    },
    labels=[f"{i+1}" for i in range(EPOCHS)],
    title="Training Accuracy",
    save_path="plotting/train_accuracy.png"
)

plot_metrics(
    metrics={
        "Exact match": test_exact_accs,
        "Male/Female": test_male_accs,
        "Smiling": test_smiling_accs,
    },
    labels=[f"Epoch {i+1}" for i in range(EPOCHS)],
    title="Testing Accuracy",
    save_path="plotting/test_accuracy.png"
)
plot_metrics(
    {
        "Training Loss": train_losses,
        "Test Loss": test_losses,
    },
    title="Loss Across Epochs",
    ylabel="BCE Loss",
    save_path="plotting/loss.png"
)

# saving
torch.save(
    best_train_model,
    "models/train_model.pth"
)
torch.save(
    best_model,
    "models/test_model.pth"
)