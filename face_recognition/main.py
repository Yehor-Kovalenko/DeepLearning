import copy
import itertools
import json
import os
import random
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from face_recognition.dataset import CelebADataset, celeba_dataset_split, balance_celeba_subset
from face_recognition.experiments import evaluate, train_one_epoch, build_model_from_config_params
from face_recognition.model import DEVICE
from face_recognition.plotting import plot_metrics, plot_umap, combine_plots

####### hyperparams and tuning
EPOCHS = 100
EXPERIMENTAL_EPOCHS = 15
EPOCHS_WITHOUT_IMPROVEMENT = 15
loss_fn = nn.BCEWithLogitsLoss()
learning_rate=1e-3
EXPERIMENTAL_VALIDATION=False # if true, goes over different architectures, if false goes over the best architecture
FULL_TRAINING = True

EXPERIMENTS = {
    "architectures": { # experiment name
        "conv16": {"channels": [16]}, # name, config
        "conv32": {"channels": [32]},
        "conv16-32": {"channels": [16, 32]},
        "conv32-64": {"channels": [32, 64]},
        "conv32-64-128": {"channels": [32, 64, 128]},
        "conv16-32-64-128": {"channels": [16, 32, 64, 128]}
    },
    "adaptivePooling": {
        "1x1": {"pooling": 1 },
        "2x2": {"pooling": 2 },
        "4x4": {"pooling": 4 },
        "8x8": {"pooling": 8 },
    }
}
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
BEST_ARCHITECTURE_PATH = RESULTS_DIR / "best_config.json"

def all_combinations(experiments):
    for combo in itertools.product(*(opts.items() for opts in experiments.values())):
        run_name = "_".join(name for name, _ in combo)   # "conv16-32_4x4"
        config = {}
        for _, params in combo:
            config.update(params)                        # {"channels": [16, 32], "pooling": 4}
        yield run_name, config
#
def run_experiment(run_name, epochs, train_loader, val_loader, model_config):
    print(f"##############################################################")
    model = build_model_from_config_params(**model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    val_history = []
    train_history = []
    best, best_state = None, None
    start_time = time.perf_counter()

    for e in range(epochs):
        start_epoch = time.perf_counter()
        train = train_one_epoch(model, optimizer=optimizer, loss_fn=loss_fn, loader=train_loader)
        val = evaluate(model, loss_fn=loss_fn, loader=val_loader)
        train_history.append(train)
        val_history.append(val)

        print(f"{run_name}: epoch {e} (time: {time.perf_counter() - start_epoch} s) | {val}")
        if best is None or val["loss"] < best["loss"]:
            best = {**val, "epoch": e + 1}
            best_state = copy.deepcopy(model.state_dict())
        elif e - best["epoch"] > EPOCHS_WITHOUT_IMPROVEMENT:
            print(f"Early stoping; current epoch {e}")
            break
    #
    model.load_state_dict(best_state)
    torch.save(best_state, f"{MODELS_DIR}/{run_name}_state.pth")
    torch.save(model, f"{MODELS_DIR}/{run_name}_model.pth")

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
        save_path=f"{RESULTS_DIR}/{run_name}_train_acc.png"
    )

    plot_metrics(
        metrics={
            "Exact match": [i["exact"] for i in val_history],
            "Male/Female": [i["male"] for i in val_history],
            "Smiling": [i["smiling"] for i in val_history],
        },
        labels=[f"{i + 1}" for i in range(len(val_history))],
        title="Validation Accuracy",
        save_path=f"{RESULTS_DIR}/{run_name}_val_acc.png"
    )
    plot_metrics(
        {
            "Train Loss": [i["loss"] for i in train_history],
            "Val Loss": [i["loss"] for i in val_history],
        },
        title="Loss Across Epochs",
        ylabel="BCE Loss",
        save_path=f"{RESULTS_DIR}/{run_name}_loss.png"
    )
    plot_umap(model, val_loader, layer="feature_extraction", save_path=f"{RESULTS_DIR}/{run_name}_umap_conv.png")
    plot_umap(model, val_loader, layer="classification", save_path=f"{RESULTS_DIR}/{run_name}_umap_classifier.png")
    #combine plots into one
    parts = [
        f"{RESULTS_DIR}/{run_name}_{suffix}.png"
        for suffix in ["train_acc", "val_acc", "loss", "umap_conv", "umap_classifier"]
    ]
    combine_plots(parts, f"{RESULTS_DIR}/{run_name}_summary.png")
    for path in parts:
        os.remove(path)
    print(f"##############################################################")

    return {
        "run_name": run_name,
        "val_exact": best["exact"],
        "val_loss": best["loss"],
        "best_epoch": best["epoch"],
        "params": sum(p.numel() for p in model.parameters()),
        "train_seconds": time.perf_counter() - start_time,
    }

if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    random.seed(42)
    #######
    # DATA read-in
    train, val, test = celeba_dataset_split()
    train = balance_celeba_subset(train, fraction=0.6)
    val = balance_celeba_subset(val, fraction=0.6)
    #

    if EXPERIMENTAL_VALIDATION:
        print(f"Running experimental architectures")
        rows = []
        #
        small_train = random.sample(train, 2000)
        small_val = random.sample(val, 400)
        small_train_dataset = CelebADataset(filenames=small_train)
        small_val_dataset = CelebADataset(filenames=small_val)
        small_train_loader = DataLoader(small_train_dataset, batch_size=128, num_workers=4, shuffle=True, persistent_workers=True)
        small_val_loader = DataLoader(small_val_dataset, batch_size=128, num_workers=4, shuffle=False, persistent_workers=True)
        #
        for run_name, config in all_combinations(EXPERIMENTS):
            result = run_experiment(run_name=run_name, epochs=EXPERIMENTAL_EPOCHS, train_loader=small_train_loader, val_loader=small_val_loader, model_config=config)
            result["config"] = config
            rows.append(result)
        df = pd.DataFrame(rows).to_csv(RESULTS_DIR / "comparison.csv", sep=';', index=False)

        # save winner to the json
        best_row = min(rows, key=lambda r: r["val_loss"])
        with open(BEST_ARCHITECTURE_PATH, "w") as f:
            json.dump({
                "run_name": best_row["run_name"],
                "config": best_row["config"]
            }, f, indent=2)
        print("Finished experimental model architecture choice")

    # read in best model state from comparison.csv (if nothing, choose the first one)
    try:
        with open(BEST_ARCHITECTURE_PATH) as f:
            winner = json.load(f)
        print(f"Winner: {winner}")
    except:
        winner = {"run_name": "conv32_1x1", "config": {"channels": [32], "pooling": 1}}
        print(f"No comparison file, choosing default winner architecture: {winner}")

    ###############
    # full training
    if FULL_TRAINING:
        print(f"Full training for : {EPOCHS} epochs")
        # data
        train_dataset = CelebADataset(filenames=train)
        val_dataset = CelebADataset(filenames=val)
        train_loader = DataLoader(train_dataset, batch_size=128, num_workers=8, shuffle=True, persistent_workers=True)
        val_loader = DataLoader(val_dataset, batch_size=128, num_workers=8, shuffle=False, persistent_workers=True)
        #
        result = run_experiment("best", epochs=EPOCHS, train_loader=train_loader, val_loader=val_loader, model_config=winner["config"])
        print(f"Best results for {winner['run_name']}: {result}")
    # choose model for testing
    if FULL_TRAINING:
        model_path = MODELS_DIR / "best_model.pth"
    elif EXPERIMENTAL_VALIDATION:
        model_path = f"{MODELS_DIR}/{winner['run_name']}_model.pth"
    else:
        model_path = MODELS_DIR / "best_model.pth"

    # full testing of the best model
    print(f"Starting testing of the best model {model_path}")
    test_dataset = CelebADataset(filenames=test)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print("Loading model to test...")
    model = torch.load(model_path, map_location=DEVICE, weights_only=False)
    print("Testing the model on the CelebA test dataset...")
    testing = evaluate(model, loss_fn, test_loader)
    print(f"Results from celeba test dataset: {testing}")