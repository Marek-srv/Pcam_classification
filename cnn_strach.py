import torch
import torch.nn as nn
from load_torch import get_loader
from transformation import get_train_transforms, get_val_transforms
from utils import train_model, plot_metrics
import os


# ---------------------------
# 1. Define CNN from scratch
# ---------------------------
class CNNScratch(nn.Module):
    def __init__(self, num_classes=2):
        super(CNNScratch, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 12 * 12, 256),  # 96x96 -> 12x12 after 3 poolings
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------
# 2. Training Script
# ---------------------------
def main():
    if torch.backends.mps.is_available():
        device = torch.device("mps")   
    elif torch.cuda.is_available():
        device = torch.device("cuda")  
    else:
        device = torch.device("cpu")   

    print("Using device:", device)

    os.makedirs("models/saved", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Data loaders
    train_loader = get_loader(
        split="train", batch_size=64,
        transform=get_train_transforms(96),
        max_samples=100000,   # total (75k per class)
        balanced=True
    )

    val_loader = get_loader(
        split="validation", batch_size=64,
        transform=get_val_transforms(96),
        max_samples=10000,    # total (5k per class)
        balanced=True
    )

    dataloaders = {"train": train_loader, "val": val_loader}
    dataset_sizes = {"train": len(train_loader.dataset), "val": len(val_loader.dataset)}

    print(f"Training samples: {dataset_sizes['train']}, Validation samples: {dataset_sizes['val']}")

    # Model
    model = CNNScratch(num_classes=2).to(device)

    # Train
    model, history = train_model(
        model, dataloaders, dataset_sizes, device,
        num_epochs=15, learning_rate=0.001
    )

    # Save best weights
    torch.save(model.state_dict(), "models/saved/cnn_scratch.pth")
    print("Model saved to models/saved/cnn_scratch.pth")

    # Plot metrics
    plot_metrics(history, save_path="results/cnn_scratch_metrics.png")


if __name__ == "__main__":
    main()
