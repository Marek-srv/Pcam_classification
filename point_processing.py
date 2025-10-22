import cv2
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# 1. Negative Image
# ----------------------------
def negative_image(img):
    return 255 - img


# ----------------------------
# 2. Thresholding
# ----------------------------
def global_threshold(img, thresh=127):
    _, binary = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY)
    return binary

def otsu_threshold(img):
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def adaptive_threshold(img, block_size=11, C=2):
    binary = cv2.adaptiveThreshold(img, 255,
                                   cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY,
                                   block_size, C)
    return binary


# ----------------------------
# 3. Logarithmic Transformation
# ----------------------------
def log_transform(img):
    img_float = img.astype(np.float32)
    c = 255 / np.log(1 + np.max(img_float))
    log_img = c * (np.log(img_float + 1))
    return np.uint8(np.clip(log_img, 0, 255))


# ----------------------------
# 4. Power-Law (Gamma) Transformation
# ----------------------------
def gamma_transform(img, gamma=1.0):
    img_float = img.astype(np.float32) / 255.0
    gamma_img = np.power(img_float, gamma)
    return np.uint8(np.clip(gamma_img * 255, 0, 255))


# ----------------------------
# 5. Bit-Plane Slicing
# ----------------------------
def bit_plane_slicing(img):
    """
    Extracts bit planes 0-7 of an 8-bit grayscale image.
    Returns list of bit-plane images.
    """
    planes = []
    for i in range(8):
        plane = np.bitwise_and(img, 1 << i)
        plane = np.where(plane > 0, 255, 0).astype(np.uint8)
        planes.append(plane)
    return planes


# ----------------------------
# Demo Runner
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


def main():
    # Load grayscale image for demo
    img = cv2.imread("/Users/sriramvishals/Ipsa_project/photo/pcam_0_label1.png", cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("❌ sample image not found at sample_images")

    # Negative Image
    neg = negative_image(img)

    # Thresholding
    th_global = global_threshold(img, 127)
    th_otsu = otsu_threshold(img)
    th_adapt = adaptive_threshold(img)

    # Log & Gamma
    log_img = log_transform(img)
    gamma_low = gamma_transform(img, 0.5)
    gamma_high = gamma_transform(img, 2.0)

    # Bit-plane slicing
    planes = bit_plane_slicing(img)

    # Display results
    show_images([img, neg], ["Original", "Negative"])
    show_images([th_global, th_otsu, th_adapt], ["Global Thresh", "Otsu", "Adaptive"])
    show_images([img, log_img], ["Original", "Log Transform"])
    show_images([gamma_low, img, gamma_high], ["Gamma 0.5", "Original", "Gamma 2.0"])

    plt.figure(figsize=(12, 6))
    for i in range(8):
        plt.subplot(2, 4, i + 1)
        plt.imshow(planes[i], cmap="gray")
        plt.title(f"Bit Plane {i}")
        plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
