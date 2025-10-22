import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import time
import copy
from torch.optim.lr_scheduler import ReduceLROnPlateau


def train_model(model, dataloaders, dataset_sizes, device, 
                num_epochs=10, learning_rate=0.001,
                weight_decay=1e-4, early_stop_patience=3):
    """
    Generic training loop for classification models.

    Args:
        model: torch.nn.Module (the model to train)
        dataloaders: dict with 'train' and 'val' DataLoader
        dataset_sizes: dict with 'train' and 'val' dataset sizes
        device: torch.device
        num_epochs: number of epochs
        learning_rate: learning rate
        weight_decay: L2 regularization (default=1e-4)
        early_stop_patience: stop if no val improvement for N epochs

    Returns:
        best_model_wts: model with best validation accuracy
        history: dict with loss and accuracy curves
    """

    # Loss & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # LR scheduler (reduces LR when val loss plateaus)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)

    # Track best model
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    # Early stopping
    epochs_no_improve = 0

    # History
    history = {"train_loss": [], "val_loss": [], 
               "train_acc": [], "val_acc": []}

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 20)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)

                optimizer.zero_grad()

                # Forward
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            # Epoch stats
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.float() / dataset_sizes[phase]   # ✅ float (MPS-safe)

            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_acc"].append(epoch_acc.item())

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            # LR scheduler step (based on val loss)
            if phase == "val":
                scheduler.step(epoch_loss)

                # Early stopping check
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= early_stop_patience:
                        print("⚠️ Early stopping triggered.")
                        model.load_state_dict(best_model_wts)
                        return model, history

        print()

    print(f"Best val Acc: {best_acc:.4f}")
    model.load_state_dict(best_model_wts)
    return model, history


def plot_metrics(history, save_path=None):
    """
    Plot training & validation loss/accuracy curves.
    """
    plt.figure(figsize=(12,5))

    # Loss
    plt.subplot(1,2,1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.legend()
    plt.title("Loss Curve")

    # Accuracy
    plt.subplot(1,2,2)
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.legend()
    plt.title("Accuracy Curve")

    if save_path:
        plt.savefig(save_path)
    plt.show()
