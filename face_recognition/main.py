import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

from face_recognition.dataset import CelebADataset
from face_recognition.model import CustomCNN, DEVICE
from face_recognition.plotting import plot_metrics

EPOCHS = 10
EXPERIMENTS_CUSTOM = {
    "baseline":   {},
}
small_ds_filenames = [
    "000001.png", "000002.png", "000003.png", "000004.png", "000005.png",
    "000006.png", "000007.png", "000008.png", "000009.png", "000010.png",
    "000011.png", "000012.png", "000013.png", "000014.png", "000015.png",
    "000016.png", "000017.png", "000018.png", "000019.png", "000020.png",
    "000021.png", "000022.png", "000023.png", "000024.png", "000025.png",
    "000026.png", "000027.png", "000028.png", "000029.png", "000030.png",
    "000031.png", "000032.png", "000033.png", "000034.png", "000035.png",
    "000036.png", "000037.png", "000038.png", "000039.png", "000040.png",
    "000041.png", "000042.png", "000043.png", "000044.png", "000045.png",
    "000046.png", "000047.png", "000048.png", "000049.png", "000050.png",
    "000051.png", "000052.png", "000053.png", "000054.png", "000055.png",
    "000056.png", "000057.png", "000058.png", "000059.png", "000060.png",
    "000061.png", "000062.png", "000063.png", "000064.png", "000065.png",
    "000066.png", "000067.png", "000068.png", "000069.png", "000070.png",
    "000071.png", "000072.png", "000073.png", "000074.png", "000075.png",
    "000076.png", "000077.png", "000078.png", "000079.png", "000080.png",
    "000081.png", "000082.png", "000083.png", "000084.png", "000085.png",
    "000086.png", "000087.png", "000088.png", "000089.png", "000090.png",
    "000091.png", "000092.png", "000093.png", "000094.png", "000095.png",
    "000096.png", "000097.png", "000098.png", "000099.png", "000100.png"
]
train_dataset = CelebADataset(filenames=small_ds_filenames)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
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
    # model.eval()
    #
    # test_loss = 0
    # test_correct = torch.zeros(2, device=DEVICE)
    # test_exact_correct = 0
    # test_total = 0
    #
    # epoch_test_y_pred = []
    # epoch_test_y_true = []
    #
    # with torch.no_grad():
    #     for data in test_loader:
    #         X = data["img"].to(DEVICE)
    #         y = data["attributes"].to(DEVICE)
    #
    #         pred = model(X)
    #         test_loss += loss_fn(pred, y).item()
    #
    #         pred_label = (torch.sigmoid(pred) >= 0.5).float()
    #
    #         test_correct += (pred_label == y).sum(dim=0)
    #         test_exact_correct += (pred_label == y).all(dim=1).sum().item()
    #
    #         test_total += y.size(0)
    #
    #         epoch_test_y_pred.extend(pred_label.cpu().numpy())
    #         epoch_test_y_true.extend(y.cpu().numpy())
    #
    # test_loss /= len(test_loader)
    # test_acc = test_correct / test_total
    #
    # test_exact_acc = test_exact_correct / test_total
    # test_male_acc = (test_correct[0] / test_total).item()
    # test_smiling_acc = (test_correct[1] / test_total).item()
    #
    # test_exact_accs.append(test_exact_acc)
    # test_male_accs.append(test_male_acc)
    # test_smiling_accs.append(test_smiling_acc)
    # test_losses.append(test_loss)
    #
    # print(
    #     f"Test results:\n"
    #     f"Exact match: {test_exact_acc * 100:.2f}%\n"
    #     f"Male/Female: {test_male_acc * 100:.2f}%\n"
    #     f"Smiling: {test_smiling_acc * 100:.2f}%\n"
    #     f"Average loss: {test_loss:.6f}\n"
    # )
    #
    # # Best model selection
    # if (best_metrics is None or test_exact_acc > best_metrics["test_exact_accuracy"]
    #         or (
    #         test_exact_acc == best_metrics["test_exact_accuracy"]
    #         and test_loss < best_metrics["test_loss"]
    # )
    # ):
    #     best_model = model
    #
    #     best_test_y_pred = epoch_test_y_pred
    #     best_test_y_true = epoch_test_y_true
    #
    #     best_metrics = {
    #         "epoch": e + 1,
    #         "train_exact_accuracy": train_exact_acc,
    #         "train_male_accuracy": train_male_acc,
    #         "train_smiling_accuracy": train_smiling_acc,
    #         "test_exact_accuracy": test_exact_acc,
    #         "test_male_accuracy": test_male_acc,
    #         "test_smiling_accuracy": test_smiling_acc,
    #         "test_loss": test_loss,
    #         # "learning_rate": learning_rate,
    #     }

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

# plot_metrics(
#     metrics={
#         "Exact match": test_exact_accs,
#         "Male/Female": test_male_accs,
#         "Smiling": test_smiling_accs,
#     },
#     labels=[f"Epoch {i+1}" for i in range(EPOCHS)],
#     title="Testing Accuracy",
#     save_path="plotting/test_accuracy.png"
# )
plot_metrics(
    {
        "Training Loss": train_losses,
        # "Test Loss": test_losses,
    },
    title="Loss Across Epochs",
    ylabel="BCE Loss",
    save_path="plotting/loss.png"
)

# saving
torch.save(
    best_train_model, #TODO reconsider change later to test model
    "models/train_model.pth"
)