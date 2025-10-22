import os
import torch
import torch.nn as nn
import torchvision.models as models
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
import joblib

from load_torch import get_loader
from transformation import get_val_transforms
from cnn_strach import CNNScratch   # your custom CNN


# ----------------------------
# Helper: Get predictions for DL models
# ----------------------------
def get_dl_predictions(model, dataloader, device):
    all_probs, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # probability of class 1
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    return all_probs, all_labels


# ----------------------------
# Helper: Logistic Regression predictions
# ----------------------------
def get_lr_predictions(clf, dataloader, feature_extractor, device):
    X_val, y_val = [], []
    feature_extractor.eval()
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            features = feature_extractor(inputs)  # 512-dim features from ResNet
            X_val.append(features.cpu())
            y_val.append(labels)
    X_val = torch.cat(X_val).numpy()
    y_val = torch.cat(y_val).numpy()
    y_prob = clf.predict_proba(X_val)[:, 1]
    return y_prob, y_val


# ----------------------------
# Main
# ----------------------------
def main():
    # ✅ Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # ✅ Validation loaders for different models
    val_loader_cnn = get_loader(
        split="validation", batch_size=64,
        transform=get_val_transforms(96),   # CNN Scratch trained on 96x96
        max_samples=5000,
        balanced=True
    )

    val_loader_resnet = get_loader(
        split="validation", batch_size=64,
        transform=get_val_transforms(224),  # ResNet18 trained on 224x224
        max_samples=5000,
        balanced=True
    )

    val_loader_effnet = get_loader(
        split="validation", batch_size=64,
        transform=get_val_transforms(224),  # EfficientNet trained on 224x224
        max_samples=5000,
        balanced=True
    )

    val_loader_lr = get_loader(
        split="validation", batch_size=64,
        transform=get_val_transforms(224),  # Logistic Regression uses ResNet features (224x224)
        max_samples=5000,
        balanced=True
    )

    results = {}

    # ----------------------------
    # CNN Scratch
    # ----------------------------
    cnn_model = CNNScratch(num_classes=2)
    cnn_model.load_state_dict(torch.load("models/saved/cnn_scratch.pth", map_location=device))
    cnn_model = cnn_model.to(device)
    probs, labels = get_dl_predictions(cnn_model, val_loader_cnn, device)
    auc = roc_auc_score(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)
    results["CNN Scratch"] = (fpr, tpr, auc)
    print(f"CNN Scratch AUC: {auc:.4f}")

    # ----------------------------
    # ResNet18
    # ----------------------------
    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 2)
    resnet.load_state_dict(torch.load("models/saved/resnet18.pth", map_location=device))
    resnet = resnet.to(device)
    probs, labels = get_dl_predictions(resnet, val_loader_resnet, device)
    auc = roc_auc_score(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)
    results["ResNet18"] = (fpr, tpr, auc)
    print(f"ResNet18 AUC: {auc:.4f}")

    # ----------------------------
    # EfficientNet-B0
    # ----------------------------
    effnet = models.efficientnet_b0(weights=None)
    effnet.classifier[1] = nn.Linear(effnet.classifier[1].in_features, 2)
    effnet.load_state_dict(torch.load("models/saved/efficientnet_b0.pth", map_location=device))
    effnet = effnet.to(device)
    probs, labels = get_dl_predictions(effnet, val_loader_effnet, device)
    auc = roc_auc_score(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)
    results["EfficientNet-B0"] = (fpr, tpr, auc)
    print(f"EfficientNet-B0 AUC: {auc:.4f}")

    # ----------------------------
    # Logistic Regression
    # ----------------------------
    clf = joblib.load("models/saved/logistic_regression.pkl")

    feature_extractor = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    feature_extractor.fc = nn.Identity()  # remove final classifier
    feature_extractor = feature_extractor.to(device)

    probs, labels = get_lr_predictions(clf, val_loader_lr, feature_extractor, device)
    auc = roc_auc_score(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)
    results["Logistic Regression"] = (fpr, tpr, auc)
    print(f"Logistic Regression AUC: {auc:.4f}")

    # ----------------------------
    # Plot ROC Curves
    # ----------------------------
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc) in results.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Model Comparison - ROC Curves")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("results/model_comparison_roc.png")
    plt.show()
    print("✅ ROC comparison saved to results/model_comparison_roc.png")


if __name__ == "__main__":
    main()
