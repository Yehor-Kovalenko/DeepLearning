import copy
import random
import time

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from face_recognition.dataset import CelebADataset, celeba_dataset_split
from face_recognition.experiments import evaluate, train_one_epoch, build_model_from_config_params
from face_recognition.model import DEVICE
from face_recognition.plotting import plot_metrics, plot_umap

print(f"Using device: {DEVICE}")
####### hyperparams and tuning
random.seed(42)
EPOCHS = 50
EXPERIMENTAL_EPOCHS = 10
EPOCHS_WITHOUT_IMPROVEMENT = 5
loss_fn = nn.BCEWithLogitsLoss()
learning_rate=1e-3
EXPERIMENTAL_VALIDATION=True # if true, goes over different architectures, if false goes over the best architecture
FULL_TRAINING = True

EXPERIMENTS = {
    "baseline": {"channels": [32]},
    "two_conv": {"channels": [32, 64]},
    "three_conv": {"channels": [32, 64, 128]},
}
#######
# DATA read-in
train, val, test = celeba_dataset_split()
#

#
def run_experiment(name, epochs, train_loader, val_loader, model_config):
    print(f"##############################################################")
    model = build_model_from_config_params(**model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    val_history = []
    train_history = []
    best, best_state = None, None
    start_time = time.perf_counter()

    for e in range(epochs):
        train = train_one_epoch(model, optimizer=optimizer, loss_fn=loss_fn, loader=train_loader)
        val = evaluate(model, loss_fn=loss_fn, loader=val_loader)
        print(f"{name}: epoch {e} | {val}")
        train_history.append(train)
        val_history.append(val)

        if best is None or val["loss"] < best["loss"]:
            best = {**val, "epoch": e + 1}
            best_state = copy.deepcopy(model.state_dict())
        elif e - best["epoch"] > EPOCHS_WITHOUT_IMPROVEMENT:
            print(f"Early stoping; current epoch {e}")
            break
    #
    model.load_state_dict(best_state)
    torch.save(best_state, f"models/{name}_state.pth")
    torch.save(model, f"models/{name}_model.pth")

    ########### plots ###################
    print(f"Plotting metrics")
    plot_metrics(
        metrics={
            "Exact match": [i["exact"] for i in train_history],
            "Male/Female": [i["male"] for i in train_history],
            "Smiling": [i["smiling"] for i in train_history],
        },
        labels=[f"{i + 1}" for i in range(len(val_history))],
        title="Training Accuracy",
        save_path=f"results/{name}_train_acc.png"
    )

    plot_metrics(
        metrics={
            "Exact match": [i["exact"] for i in val_history],
            "Male/Female": [i["male"] for i in val_history],
            "Smiling": [i["smiling"] for i in val_history],
        },
        labels=[f"{i + 1}" for i in range(len(val_history))],
        title="Validation Accuracy",
        save_path=f"results/{name}_val_acc.png"
    )
    plot_metrics(
        {
            "Train Loss": [i["loss"] for i in train_history],
            "Val Loss": [i["loss"] for i in val_history],
        },
        title="Loss Across Epochs",
        ylabel="BCE Loss",
        save_path=f"results/{name}_loss.png"
    )
    plot_umap(model, val_loader, layer="feature_extraction", save_path=f"results/{name}_umap_conv.png")
    plot_umap(model, val_loader, layer="classification", save_path=f"results/{name}_umap_classifier.png")
    print(f"##############################################################")

    return {
        "name": name,
        "val_exact": best["exact"],
        "val_loss": best["loss"],
        "best_epoch": best["epoch"],
        "params": sum(p.numel() for p in model.parameters()),
        "train_seconds": time.perf_counter() - start_time,
    }

if EXPERIMENTAL_VALIDATION:
    print(f"Running experimental architectures")
    rows = []
    #
    small_train = random.sample(train, 100)
    small_val = random.sample(val, 100)
    small_train_dataset = CelebADataset(filenames=small_train)
    small_val_dataset = CelebADataset(filenames=small_val)
    small_train_loader = DataLoader(small_train_dataset, batch_size=64, shuffle=True)
    small_val_loader = DataLoader(small_val_dataset, batch_size=64, shuffle=False)
    #
    for name, config in EXPERIMENTS.items():
        result = run_experiment(name, EXPERIMENTAL_EPOCHS, train_loader=small_train_loader, val_loader=small_val_loader, model_config=config)
        rows.append(result)
    df = pd.DataFrame(rows).to_csv("results/comparison.csv", index=False)
    print("Finished experimental model architecture choice")

#
# read in best model state from comparison.csv (if nothing, choose the first one)
try:
    comparison = pd.read_csv("results/comparison.csv")
    winner = comparison.loc[comparison["val_loss"].idxmin(), "name"]
    print(f"Winner: {winner}")
except:
    winner = "baseline"
    print(f"No comparison file, choosing default winner architecture: {winner}")

###############
# full training
if FULL_TRAINING:
    print(f"Full training for : {EPOCHS} epochs")
    # data
    train_dataset = CelebADataset(filenames=train)
    val_dataset = CelebADataset(filenames=val)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    #
    result = run_experiment("best", epochs=EPOCHS, train_loader=train_loader, val_loader=val_loader, model_config=EXPERIMENTS[winner])
    print(f"Best results for {winner}: {result}")
# choose model for testing
if FULL_TRAINING:
    model_path = "models/best_model.pth"
elif EXPERIMENTAL_VALIDATION:
    model_path = f"models/{winner}_model.pth"
else:
    model_path = "models/best_model.pth"

# full testing of the best model
print(f"Starting testing of the best model {model_path}")
test_dataset = CelebADataset(filenames=test)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print("Loading model to test...")
model = torch.load("models/best_model.pth", map_location=DEVICE, weights_only=False)
testing = evaluate(model, loss_fn, test_loader)
print(f"Results from celeba test dataset: {testing}")