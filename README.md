# 🩺 PCam Binary Classification Project  

This project implements **binary classification on the PatchCamelyon (PCam) dataset**, a benchmark for histopathology image analysis. The pipeline includes **image preprocessing, deep learning models, classical ML models, and a Streamlit interface** for easy interaction.  

---

## 🚀 Features  

### 🔹 Preprocessing (Low & Medium Level Image Processing)  
- **Point Processing:** Negative image, Thresholding (Global, Otsu, Adaptive), Log/Gamma Transform, Bit-Plane Slicing  
- **Enhancement:** Histogram Equalization, CLAHE, Spatial Filtering (Mean, Gaussian, Median), Edge Detection (Sobel, Laplacian)  
- **Restoration:** Noise addition (Gaussian, Salt & Pepper), Denoising (Gaussian, Median, Bilateral), Deblurring (Inverse, Wiener)  
- **Geometric:** Scaling, Rotation, Translation, Affine & Perspective Transformations  

### 🔹 Deep Learning Models  
1. **CNN from Scratch** – custom 3-layer CNN  
2. **ResNet18 (Pretrained)** – fine-tuned on PCam  
3. **EfficientNet-B0 (Pretrained)** – modern lightweight model  
4. **Logistic Regression (Baseline)** – features extracted from pretrained ResNet  

### 🔹 Streamlit App  
- **Page 1: Preprocessing**  
  Upload an image → Select preprocessing type → Visualize results side-by-side.  

- **Page 2: Model Predictions**  
  Upload a histopathology image → Get predictions (0 = Negative, 1 = Positive) from **all models**.  

- **Page 3: Model Comparison**  
  View **ROC Curves & AUC scores** to compare CNN, ResNet18, EfficientNet, and Logistic Regression.  

---

## 📂 Project Structure  

```
📦 Ipsa_project
├── dataset/
│   ├── load_torch.py              # Torch dataset + loaders
│   ├── transformations.py         # Augmentations & transforms
│
├── models/
│   ├── cnn_scratch.py             # Custom CNN
│   ├── resnet_18.py               # ResNet18
│   ├── efficientnet_b0.py         # EfficientNet-B0
│   └── logistic_regression.py     # Logistic regression baseline
│
├── preprocessing/
│   ├── point_processing.py
│   ├── enhancement.py
│   ├── restoration.py
│   └── geometric.py
│
├── utils.py                       # Training loop, metrics
├── model_comparison.py            # AUC & ROC comparison script
├── app.py                         # Streamlit interface
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## ⚙️ Installation  

1. Clone the repository:  
   ```bash
   git clone https://github.com/your-repo/pcam-classification.git
   cd pcam-classification
   ```

2. Create & activate virtual environment:  
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # (Mac/Linux)
   .venv\Scripts\activate      # (Windows)
   ```

3. Install dependencies:  
   ```bash
   pip install -r requirements.txt
   ```

4. Download PCam dataset (via TensorFlow Datasets inside code).  

---

## ▶️ Usage  

### Train Models  
```bash
python models/cnn_scratch.py
python models/resnet_18.py
python models/efficientnet_b0.py
python models/logistic_regression.py
```

### Compare Models  
```bash
python model_comparison.py
```

### Launch Streamlit App  
```bash
streamlit run app.py
```

---

 
# Pcam_classification
