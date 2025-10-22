import os
import torch
import torch.nn as nn
import torchvision.models as models
from load_torch import get_loader
from transformation import get_train_transforms, get_val_transforms
from utils import train_model, plot_metrics


def main():
    # ✅ Device setup (MPS for Apple Silicon)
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

    # ✅ Balanced subset loaders (start smaller, scale later)
    train_loader = get_loader(
        split="train", batch_size=64,
        transform=get_train_transforms(224),   # EfficientNet expects 224x224
        max_samples=150000,                     
        balanced=True
    )

    val_loader = get_loader(
        split="validation", batch_size=64,
        transform=get_val_transforms(224),
        max_samples=10000,
        balanced=True
    )

    dataloaders = {"train": train_loader, "val": val_loader}
    dataset_sizes = {"train": len(train_loader.dataset), "val": len(val_loader.dataset)}

    print(f"Training samples: {dataset_sizes['train']}, Validation samples: {dataset_sizes['val']}")

    # ✅ Load pretrained EfficientNet-B0
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # ✅ Unfreeze last 3 blocks + classifier
    for param in model.features[6:].parameters():  
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Replace final classifier (EfficientNet has classifier[1] as FC layer)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)

    model = model.to(device)

    # ✅ Train
    model, history = train_model(
        model, dataloaders, dataset_sizes, device,
        num_epochs=15, learning_rate=1e-4   # lower LR for stable fine-tuning
    )

    # Save best weights
    torch.save(model.state_dict(), "models/saved/efficientnet_b0.pth")
    print("✅ Model saved to models/saved/efficientnet_b0.pth")

    # Plot metrics
    plot_metrics(history, save_path="results/efficientnet_b0_metrics.png")


if __name__ == "__main__":
    main()
