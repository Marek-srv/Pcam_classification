import os
import torch
import torch.nn as nn
import torchvision.models as models
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
from load_torch import get_loader
from transformation import get_val_transforms, get_train_transforms


# ----------------------------
# Helper: Extract Features
# ----------------------------
def extract_features(dataloader, model, device):
    features, labels = [], []
    model.eval()
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)  # (batch_size, feature_dim)
            features.append(outputs.cpu())
            labels.append(targets)
    return torch.cat(features), torch.cat(labels)


# ----------------------------
# Main
# ----------------------------
def main():
    # ✅ Device setup
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # ✅ Load ResNet18 as frozen feature extractor
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.fc = nn.Identity()  # remove final classifier → outputs 512-dim features
    resnet = resnet.to(device)
    resnet.eval()

    # ✅ Data loaders (small subset for speed)
    train_loader = get_loader(
        split="train", batch_size=64,
        transform=get_train_transforms(224),
        max_samples=150000,  # subset for fast training
        balanced=True
    )

    val_loader = get_loader(
        split="validation", batch_size=64,
        transform=get_val_transforms(224),
        max_samples=10000,
        balanced=True
    )

    # ✅ Extract features
    print("Extracting features...")
    X_train, y_train = extract_features(train_loader, resnet, device)
    X_val, y_val = extract_features(val_loader, resnet, device)

    # ✅ Train Logistic Regression
    print("Training Logistic Regression...")
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", n_jobs=-1)
    clf.fit(X_train.numpy(), y_train.numpy())

    # ✅ Save model
    os.makedirs("models/saved", exist_ok=True)
    joblib.dump(clf, "models/saved/logistic_regression.pkl")
    print("✅ Logistic Regression model saved to models/saved/logistic_regression.pkl")

    # ✅ Evaluate
    y_pred = clf.predict(X_val.numpy())
    y_prob = clf.predict_proba(X_val.numpy())[:, 1]

    acc = accuracy_score(y_val.numpy(), y_pred)
    auc = roc_auc_score(y_val.numpy(), y_prob)

    print(f"Logistic Regression - Acc: {acc:.4f}, AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
