import os
import torch
import torch.nn as nn
import torchvision.models as models
from load_torch import get_loader
from transformation import get_train_transforms, get_val_transforms
from utils import train_model, plot_metrics


def main():
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # Ensure directories exist
    os.makedirs("models/saved", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # ✅ Balanced subset loaders (smaller, 128x128 for speed)
    train_loader = get_loader(
        split="train", batch_size=100,
        transform=get_train_transforms(128),  # resize smaller
        max_samples=150000,   # total (25k per class)
        balanced=True
    )

    val_loader = get_loader(
        split="validation", batch_size=60,
        transform=get_val_transforms(128),
        max_samples=10000,    # total (2.5k per class)
        balanced=True
    )

    dataloaders = {"train": train_loader, "val": val_loader}
    dataset_sizes = {"train": len(train_loader.dataset), "val": len(val_loader.dataset)}

    print(f"Training samples: {dataset_sizes['train']}, Validation samples: {dataset_sizes['val']}")

    # ✅ Load pretrained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer3.parameters():
        param.requires_grad = True
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True

    # Replace final layer for binary classification (trainable)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)

    model = model.to(device)

    # Train
    model, history = train_model(
        model, dataloaders, dataset_sizes, device,
        num_epochs=15, learning_rate=0.0001   
    )

    # Save best weights
    torch.save(model.state_dict(), "models/saved/resnet18.pth")
    print("✅ Model saved to models/saved/resnet18.pth")

    # Plot metrics
    plot_metrics(history, save_path="results/resnet18_metrics.png")


if __name__ == "__main__":
    main()
