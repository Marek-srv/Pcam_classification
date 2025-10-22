import cv2
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# 1. Histogram Equalization
# ----------------------------
def global_histogram_equalization(img):
    return cv2.equalizeHist(img)

def clahe_equalization(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img)


# ----------------------------
# 2. Spatial Filtering
# ----------------------------
def mean_filter(img, ksize=5):
    return cv2.blur(img, (ksize, ksize))

def gaussian_filter(img, ksize=5, sigma=1):
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)

def median_filter(img, ksize=5):
    return cv2.medianBlur(img, ksize)


# ----------------------------
# 3. Edge Enhancement
# ----------------------------
def laplacian_filter(img):
    lap = cv2.Laplacian(img, cv2.CV_64F)
    return cv2.convertScaleAbs(lap)

def sobel_operator(img):
    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    sobel_x = cv2.convertScaleAbs(sobel_x)
    sobel_y = cv2.convertScaleAbs(sobel_y)
    sobel_combined = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)
    return sobel_x, sobel_y, sobel_combined


# ----------------------------
# Helper: Show Images
# ----------------------------
def show_images(images, titles, cmap="gray"):
    n = len(images)
    plt.figure(figsize=(15, 5))
    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(images[i], cmap=cmap)
        plt.title(titles[i])
        plt.axis("off")
    plt.show()


# ----------------------------
# Demo Runner
# ----------------------------
def main():
    # Load grayscale image for demo
    img = cv2.imread("/Users/sriramvishals/Ipsa_project/photo/pcam_0_label1.png", cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("❌ sample image not found at sample_images")

    # Histogram Equalization
    global_eq = global_histogram_equalization(img)
    clahe_eq = clahe_equalization(img)

    show_images([img, global_eq, clahe_eq], ["Original", "Global HistEq", "CLAHE"])

    # Spatial Filtering
    mean_img = mean_filter(img, 5)
    gauss_img = gaussian_filter(img, 5, 1)
    median_img = median_filter(img, 5)

    show_images([mean_img, gauss_img, median_img], ["Mean", "Gaussian", "Median"])

    # Edge Enhancement
    lap = laplacian_filter(img)
    sobel_x, sobel_y, sobel_combined = sobel_operator(img)

    show_images([lap], ["Laplacian"])
    show_images([sobel_x, sobel_y, sobel_combined], ["Sobel X", "Sobel Y", "Combined"])


if __name__ == "__main__":
    main()
