import streamlit as st
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import joblib

# Import preprocessing modules
import point_processing as pp
import enhancement as enh
import restoration as res
import geometric as geo
from cnn_strach import CNNScratch  # your scratch CNN class


# ----------------------------
# Helpers
# ----------------------------
def pil_to_gray(img_pil):
    img = np.array(img_pil.convert("RGB"))
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

def np_to_pil(img_np):
    if img_np.ndim == 2:  # grayscale
        return Image.fromarray(img_np)
    return Image.fromarray(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB))

def pil_to_tensor(img_pil, size=96):
    img = np.array(img_pil.convert("RGB"))
    img = cv2.resize(img, (size, size))
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
    return img.unsqueeze(0)


# ----------------------------
# Load Models (cached)
# ----------------------------
@st.cache_resource
def load_all_models(device):
    models_dict = {}

    # Logistic Regression
    clf = joblib.load("models/saved/logistic_regression.pkl")
    feat_extractor = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    feat_extractor.fc = nn.Identity()
    feat_extractor.to(device).eval()
    models_dict["Logistic Regression"] = (clf, feat_extractor, 224)

    # CNN Scratch
    cnn = CNNScratch(num_classes=2)
    cnn.load_state_dict(torch.load("models/saved/cnn_scratch.pth", map_location=device))
    cnn.to(device).eval()
    models_dict["CNN Scratch"] = (cnn, 96)

    # ResNet18
    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 2)
    resnet.load_state_dict(torch.load("models/saved/resnet18.pth", map_location=device))
    resnet.to(device).eval()
    models_dict["ResNet18"] = (resnet, 224)

    # EfficientNet-B0
    effnet = models.efficientnet_b0(weights=None)
    effnet.classifier[1] = nn.Linear(effnet.classifier[1].in_features, 2)
    effnet.load_state_dict(torch.load("models/saved/efficientnet_b0.pth", map_location=device))
    effnet.to(device).eval()
    models_dict["EfficientNet-B0"] = (effnet, 224)

    return models_dict


# ----------------------------
# Prediction Helpers
# ----------------------------
def predict_dl(model, img_tensor, device):
    with torch.no_grad():
        outputs = model(img_tensor.to(device))
        probs = torch.softmax(outputs, dim=1)[0]
        pred = torch.argmax(probs).item()
        confidence = probs[pred].item()
        return pred, confidence

def predict_lr(clf, feat_extractor, img_tensor, device):
    with torch.no_grad():
        features = feat_extractor(img_tensor.to(device))
    X = features.cpu().numpy()
    prob = clf.predict_proba(X)[0, 1]
    pred = int(prob >= 0.5)
    confidence = prob if pred == 1 else 1 - prob
    return pred, confidence


# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="Pcam Binary Classification", layout="wide")
st.title("Pcam Binary Classification")

# 🔹 One uploader for both tabs
uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    img_pil = Image.open(uploaded_file)
    gray = pil_to_gray(img_pil)

    tab1, tab2 = st.tabs(["🔧 Preprocessing", "🤖 Model Predictions"])

    # =====================================================
    # TAB 1: Preprocessing
    # =====================================================
    with tab1:
        st.header("Image Preprocessing Demo")

        category = st.selectbox(
            "Select Preprocessing Category",
            ["Point Processing", "Enhancement", "Restoration", "Geometric"]
        )

        st.subheader("Original Image")
        st.image(img_pil, caption="Original", width=200)

        if category == "Point Processing":
            st.subheader("Point Processing Results")
            st.image(np_to_pil(pp.negative_image(gray)), caption="Negative", width=200)
            st.image(np_to_pil(pp.global_threshold(gray, 127)), caption="Global Threshold", width=200)
            st.image(np_to_pil(pp.otsu_threshold(gray)), caption="Otsu Threshold", width=200)
            st.image(np_to_pil(pp.adaptive_threshold(gray)), caption="Adaptive Threshold", width=200)
            st.image(np_to_pil(pp.log_transform(gray)), caption="Log Transform", width=200)
            st.image(np_to_pil(pp.gamma_transform(gray, 0.5)), caption="Gamma 0.5", width=200)
            st.image(np_to_pil(pp.gamma_transform(gray, 2.0)), caption="Gamma 2.0", width=200)
            planes = pp.bit_plane_slicing(gray)
            st.subheader("Bit Planes")
            cols = st.columns(4)
            for i, plane in enumerate(planes):
                cols[i % 4].image(np_to_pil(plane), caption=f"Bit {i}", width=200)

        elif category == "Enhancement":
            st.subheader("Enhancement Results")
            st.image(np_to_pil(enh.global_histogram_equalization(gray)), caption="Histogram Equalization", width=200)
            st.image(np_to_pil(enh.clahe_equalization(gray)), caption="CLAHE Equalization", width=200)
            st.image(np_to_pil(enh.mean_filter(gray)), caption="Mean Filter", width=200)
            st.image(np_to_pil(enh.gaussian_filter(gray)), caption="Gaussian Filter", width=200)
            st.image(np_to_pil(enh.median_filter(gray)), caption="Median Filter", width=200)
            st.image(np_to_pil(enh.laplacian_filter(gray)), caption="Laplacian Filter", width=200)
            sobel_x, sobel_y, sobel_comb = enh.sobel_operator(gray)
            cols = st.columns(3)
            cols[0].image(np_to_pil(sobel_x), caption="Sobel X", width=200)
            cols[1].image(np_to_pil(sobel_y), caption="Sobel Y", width=200)
            cols[2].image(np_to_pil(sobel_comb), caption="Sobel Combined", width=200)

        elif category == "Restoration":
            st.subheader("Restoration Results")
            gauss_noisy = res.add_gaussian_noise(gray)
            sp_noisy = res.add_salt_pepper_noise(gray)
            st.image(np_to_pil(gauss_noisy), caption="Gaussian Noise", width=200)
            st.image(np_to_pil(sp_noisy), caption="Salt & Pepper Noise", width=200)
            st.image(np_to_pil(res.gaussian_denoise(gauss_noisy)), caption="Gaussian Denoised", width=200)
            st.image(np_to_pil(res.median_denoise(sp_noisy)), caption="Median Denoised", width=200)
            st.image(np_to_pil(res.bilateral_denoise(gauss_noisy)), caption="Bilateral Denoised", width=200)
            kernel = np.ones((5, 5)) / 25
            blurred = cv2.filter2D(gray, -1, kernel)
            st.image(np_to_pil(blurred), caption="Blurred Image", width=200)
            st.image(np_to_pil(res.inverse_filter(blurred, kernel)), caption="Inverse Restored", width=200)
            st.image(np_to_pil(res.wiener_filter(blurred, kernel)), caption="Wiener Restored", width=200)

        elif category == "Geometric":
            st.subheader("Geometric Results")
            st.image(np_to_pil(geo.scale_image(gray, 0.5, 0.5)), caption="Scaled", width=200)
            st.image(np_to_pil(geo.translate_image(gray, 50, 50)), caption="Translated", width=200)
            st.image(np_to_pil(geo.rotate_image(gray, 45)), caption="Rotated", width=200)
            st.image(np_to_pil(geo.affine_transform(gray)), caption="Affine", width=200)
            st.image(np_to_pil(geo.perspective_transform(gray)), caption="Perspective", width=200)

    # =====================================================
    # TAB 2: Model Predictions
    # =====================================================
    with tab2:
        st.header("Model Predictions")

        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        st.write(f"Using device: **{device}**")

        models_dict = load_all_models(device)

        st.subheader("Predictions")
        for name in ["Logistic Regression", "CNN Scratch", "ResNet18", "EfficientNet-B0"]:
            model_info = models_dict[name]
            if name == "Logistic Regression":
                clf, feat_extractor, size = model_info
                img_tensor = pil_to_tensor(img_pil, size)
                pred, confidence = predict_lr(clf, feat_extractor, img_tensor, device)
            else:
                model, size = model_info
                img_tensor = pil_to_tensor(img_pil, size)
                pred, confidence = predict_dl(model, img_tensor, device)

            st.write(f"**{name}:** Prediction = {pred}, Confidence = {confidence:.2%}")
